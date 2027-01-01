//! RIFF/AVI demuxer for audio and video streams.
//!
//! The parser follows the Microsoft RIFF/AVI file format description: a
//! `RIFF` `'AVI '` container holds a `LIST 'hdrl'` with the main header
//! (`avih`) and one `LIST 'strl'` per stream (`strh` plus a `strf` format
//! block), a `LIST 'movi'` of interleaved sample chunks (optionally grouped
//! in `LIST 'rec '` lists) and an `idx1` index mapping chunk offsets to
//! keyframe flags.
//!
//! The sample API mirrors [`oc_mkv`](https://docs.rs/oc-mkv) and
//! [`oc_mp4`](https://docs.rs/oc-mp4): [`Movie::open`] parses a borrowed
//! buffer, [`Movie::video_track`] / [`Movie::audio_track`] pick the default
//! tracks, and [`Movie::samples`] exposes the chunks in file order with
//! presentation timestamps derived from each stream header's
//! `dwScale`/`dwRate` timebase.  Samples borrow their payload bytes from the
//! input buffer, so callers keep it alive for the lifetime of [`Movie`];
//! [`OwnedMovie`] is the path-based equivalent.
//!
//! The crate is dependency free and implements the container from the
//! specification.  Features outside the specification subset handled here
//! (RF64, OpenDML `AVIX` segments, OpenDML `indx`/`ix##` indexes) are
//! rejected with named errors rather than guessed at.

use std::collections::HashMap;
use std::fmt;

mod places;

pub use places::{find_sound, Sound};

const AVIF_HASINDEX: u32 = 0x10;
const AVISF_DISABLED: u32 = 0x01;

const AVIIF_LIST: u32 = 0x01;
const AVIIF_KEYFRAME: u32 = 0x10;

const CHUNK_RIFF: [u8; 4] = *b"RIFF";
const CHUNK_RF64: [u8; 4] = *b"RF64";
const CHUNK_LIST: [u8; 4] = *b"LIST";
const CHUNK_IDX1: [u8; 4] = *b"idx1";
const CHUNK_INDX: [u8; 4] = *b"indx";
const CHUNK_JUNK: [u8; 4] = *b"JUNK";
const CHUNK_PAD: [u8; 4] = *b"PAD ";
const FORM_AVI: [u8; 4] = *b"AVI ";
const FORM_AVIX: [u8; 4] = *b"AVIX";
const FORM_HDRL: [u8; 4] = *b"hdrl";
const FORM_MOVI: [u8; 4] = *b"movi";
const FORM_REC: [u8; 4] = *b"rec ";
const FORM_STRL: [u8; 4] = *b"strl";
const FORM_ODML: [u8; 4] = *b"odml";
const LIST_AVIH: [u8; 4] = *b"avih";
const LIST_STRH: [u8; 4] = *b"strh";
const LIST_STRF: [u8; 4] = *b"strf";
const LIST_STRN: [u8; 4] = *b"strn";
const LIST_DMLH: [u8; 4] = *b"dmlh";

/// Errors the demuxer can return.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Input does not start with a RIFF `'AVI '` header.
    NotAvi,
    /// An AVI sub-feature this demuxer does not implement.
    Unsupported(&'static str),
    /// A chunk or field ran past the end of its parent or the buffer.
    Truncated(&'static str),
    /// Structurally invalid RIFF/AVI data.
    Malformed(&'static str),
    /// Reading the input file failed (`open_file` only).
    Io(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotAvi => write!(f, "input is not an AVI file"),
            Error::Unsupported(what) => write!(f, "unsupported AVI feature: {what}"),
            Error::Truncated(what) => write!(f, "truncated {what}"),
            Error::Malformed(what) => write!(f, "malformed AVI: {what}"),
            Error::Io(e) => write!(f, "io error: {e}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// True when `data` starts with a RIFF (or RF64) AVI form header.
///
/// The OpenDML `AVIX` and 64-bit `RF64` spellings are recognized here so
/// callers can route them to [`Movie::open`] and receive the named
/// unsupported-feature error instead of a generic decode failure.
pub fn is_avi(data: &[u8]) -> bool {
    data.len() >= 12
        && (&data[0..4] == CHUNK_RIFF || &data[0..4] == CHUNK_RF64)
        && (&data[8..12] == FORM_AVI || &data[8..12] == FORM_AVIX)
}

/// Kind of an AVI stream (`fccType` in `AVIStreamHeader`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackKind {
    Video,
    Audio,
    Other,
}

/// Codec identified from the stream header / format block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    // Video codecs (BI_RGB / compressed FOURCC in `strf`).
    Avc,
    Hevc,
    Vp8,
    Vp9,
    Av1,
    Mjpeg,
    RawVideo,
    UnknownVideo([u8; 4]),
    // Audio codecs (wFormatTag in `strf`).
    Pcm,
    IeeeFloat,
    Mp3,
    MpegAudio,
    Aac,
    UnknownAudio(u16),
}

impl Codec {
    /// Map a video compression FOURCC (`biCompression` / `fccHandler`).
    /// Matching is ASCII case-insensitive, like the common AVI tags
    /// (`H264`/`h264`, `hvc1`/`HVC1`, `av01`/`AV01`).
    pub fn from_video_fourcc(tag: [u8; 4]) -> Codec {
        let upper = [
            tag[0].to_ascii_uppercase(),
            tag[1].to_ascii_uppercase(),
            tag[2].to_ascii_uppercase(),
            tag[3].to_ascii_uppercase(),
        ];
        match &upper {
            b"H264" | b"X264" | b"AVC1" | b"DAVC" => Codec::Avc,
            b"HEVC" | b"H265" | b"HVC1" | b"HEV1" => Codec::Hevc,
            b"VP80" | b"VP08" => Codec::Vp8,
            b"VP90" | b"VP09" => Codec::Vp9,
            b"AV01" => Codec::Av1,
            b"MJPG" | b"JPEG" => Codec::Mjpeg,
            [0, 0, 0, 0]
            | b"DIB "
            | b"RGB "
            | b"RGB2"
            | b"RGB3"
            | b"RGB4"
            | b"RGBA"
            | b"I420"
            | b"IYUV"
            | b"YV12"
            | b"YUY2"
            | b"UYVY"
            | b"Y800"
            | b"Y8  " => Codec::RawVideo,
            _ => Codec::UnknownVideo(tag),
        }
    }

    /// Map an audio `wFormatTag` (WAVE format tag).  `WAVE_FORMAT_EXTENSIBLE`
    /// is resolved by the caller to its sub-format tag before calling this.
    pub fn from_audio_format(tag: u16) -> Codec {
        match tag {
            0x0001 => Codec::Pcm,
            0x0003 => Codec::IeeeFloat,
            0x0050 => Codec::MpegAudio,
            0x0055 => Codec::Mp3,
            0x00FF => Codec::Aac,
            other => Codec::UnknownAudio(other),
        }
    }

    /// Stable short name, also used as the `oc-codecs` registry id for codecs
    /// the registry ships (`"hevc"`, `"avc"`, `"vp8"`, `"vp9"`, `"av1"`,
    /// `"mjpeg"`).
    pub fn name(self) -> &'static str {
        match self {
            Codec::Avc => "avc",
            Codec::Hevc => "hevc",
            Codec::Vp8 => "vp8",
            Codec::Vp9 => "vp9",
            Codec::Av1 => "av1",
            Codec::Mjpeg => "mjpeg",
            Codec::RawVideo => "rawvideo",
            Codec::UnknownVideo(_) => "unknown",
            Codec::Pcm => "pcm",
            Codec::IeeeFloat => "ieee_float",
            Codec::Mp3 => "mp3",
            Codec::MpegAudio => "mpeg_audio",
            Codec::Aac => "aac",
            Codec::UnknownAudio(_) => "unknown",
        }
    }

    /// Identifier in the `oc-codecs` video registry, when it has an adapter.
    pub fn registry_id(self) -> Option<&'static str> {
        match self {
            Codec::Avc => Some("avc"),
            Codec::Hevc => Some("hevc"),
            Codec::Vp8 => Some("vp8"),
            Codec::Vp9 => Some("vp9"),
            Codec::Av1 => Some("av1"),
            Codec::Mjpeg => Some("mjpeg"),
            _ => None,
        }
    }
}

/// The `MainAVIHeader` (`avih`) fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MainHeader {
    pub micro_sec_per_frame: u32,
    pub max_bytes_per_sec: u32,
    pub padding_granularity: u32,
    pub flags: u32,
    pub total_frames: u32,
    pub initial_frames: u32,
    pub streams: u32,
    pub suggested_buffer_size: u32,
    pub width: u32,
    pub height: u32,
    pub reserved: [u32; 4],
}

impl MainHeader {
    /// Frame rate declared by `dwMicroSecPerFrame` (0 when unset).
    pub fn fps(&self) -> f64 {
        if self.micro_sec_per_frame == 0 {
            0.0
        } else {
            1_000_000.0 / self.micro_sec_per_frame as f64
        }
    }

    /// True when `AVIF_HASINDEX` is set.
    pub fn has_index_flag(&self) -> bool {
        self.flags & AVIF_HASINDEX != 0
    }
}

/// One entry from the `idx1` index chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexEntry {
    pub chunk_id: [u8; 4],
    pub flags: u32,
    /// Chunk offset relative to the `movi` fourcc (or another base chosen
    /// by the writer; see [`Movie::index_base`]).
    pub offset: u32,
    pub size: u32,
}

impl IndexEntry {
    /// True when `AVIIF_KEYFRAME` is set.
    pub fn is_keyframe(&self) -> bool {
        self.flags & AVIIF_KEYFRAME != 0
    }

    /// True when this entry describes a `LIST` rather than a sample chunk.
    pub fn is_list(&self) -> bool {
        self.flags & AVIIF_LIST != 0
    }

    /// Printable chunk id, e.g. `"00dc"`.
    pub fn chunk_name(&self) -> String {
        fourcc_string(self.chunk_id)
    }
}

/// One stream from the `LIST 'hdrl'` / `LIST 'strl'`.
#[derive(Clone, Debug)]
pub struct Track<'a> {
    /// Stream index (`00`, `01`, ... in `movi` chunk ids).
    pub number: u32,
    pub kind: TrackKind,
    pub codec: Codec,
    /// Codec tag as stored in the file: the video FOURCC or an audio tag
    /// name such as `"PCM"`, `"MP3"`, `"AAC"`.
    pub codec_tag: String,
    /// Alias for [`Track::codec_tag`], mirroring `oc_mkv::Track::codec_id`.
    pub codec_id: String,
    /// Stream name from an optional `strn` chunk.
    pub name: String,
    /// `fccHandler` from `AVIStreamHeader`.
    pub handler: [u8; 4],
    pub enabled: bool,
    /// `dwFlags` from `AVIStreamHeader`.
    pub flags: u32,
    /// Coded pixel size for video tracks.
    pub width: u32,
    pub height: u32,
    /// Video DIB rows are stored bottom-up when `biHeight` is positive;
    /// this is true when the header carried a negative `biHeight`.
    pub top_down: bool,
    /// Audio sampling rate in Hz (0 for non-audio tracks).
    pub sample_rate: f64,
    pub channels: u32,
    /// Video `biBitCount` or audio `wBitsPerSample`.
    pub bit_depth: u32,
    pub block_align: u16,
    /// Raw audio `wFormatTag` (or 0 for video).
    pub format_tag: u16,
    /// Video `biCompression` bytes (or audio format tag little-endian).
    pub fourcc: [u8; 4],
    /// `AVIStreamHeader` timebase: `dwScale` / `dwRate` seconds per sample.
    pub scale: u32,
    pub rate: u32,
    pub start: u32,
    pub length: u32,
    pub sample_size: u32,
    /// Codec configuration bytes: the `strf` tail after BITMAPINFOHEADER
    /// for video (often Annex-B parameter sets), or the WAVEFORMATEX
    /// extension for audio (e.g. `AudioSpecificConfig` for AAC).
    pub extradata: &'a [u8],
    /// Raw `strf` payload, useful for wrapping PCM/float audio in a WAVE
    /// header.
    pub format: &'a [u8],
}

impl<'a> Track<'a> {
    /// The format tag of sound, of `WAVE_FORMAT_EXTENSIBLE` that of the format inside.
    pub fn inner_format_tag(&self) -> u16 {
        let inside = self.format.get(18..).and_then(sub_format);
        let inside = inside.filter(|_| self.format_tag == 0xFFFE);
        inside.unwrap_or(self.format_tag)
    }

    pub fn is_video(&self) -> bool {
        self.kind == TrackKind::Video
    }

    pub fn is_audio(&self) -> bool {
        self.kind == TrackKind::Audio
    }

    /// Frames (or audio chunks) per second from `dwRate / dwScale`.
    pub fn fps(&self) -> f64 {
        if self.scale == 0 {
            0.0
        } else {
            self.rate as f64 / self.scale as f64
        }
    }

    /// Duration announced by `dwLength` in nanoseconds.
    pub fn duration_ns(&self) -> u64 {
        if self.rate == 0 || self.scale == 0 {
            return 0;
        }
        let num = self.length as u128 * self.scale as u128 * 1_000_000_000u128;
        (num / self.rate as u128).min(u64::MAX as u128) as u64
    }
}

/// One demuxed AVI chunk (sample).
#[derive(Clone, Copy, Debug)]
pub struct Sample<'a> {
    /// Index into `Movie::tracks`.
    pub track: usize,
    /// Stream number encoded in the chunk id's first two bytes.
    pub stream_number: u32,
    /// Sample bytes borrowed from the input buffer (chunk padding excluded).
    pub data: &'a [u8],
    /// Presentation timestamp in nanoseconds, derived from `dwScale`/`dwRate`.
    pub pts_ns: i64,
    /// Duration in nanoseconds when the timebase defines one.
    pub duration_ns: Option<u64>,
    /// True when `idx1` marks `AVIIF_KEYFRAME` (or when no index entry is
    /// available to say otherwise).
    pub keyframe: bool,
}

/// A parsed RIFF/AVI file.  Samples are in `movi` file order across tracks.
#[derive(Clone, Debug)]
pub struct Movie<'a> {
    pub header: MainHeader,
    /// `dwTotalFrames` from an OpenDML `dmlh` chunk, when present.
    pub open_dml_frames: Option<u32>,
    pub tracks: Vec<Track<'a>>,
    pub samples: Vec<Sample<'a>>,
    /// Raw `idx1` entries in file order (empty when the file has no index).
    pub index: Vec<IndexEntry>,
    /// Absolute offset of the `movi` fourcc (the standard base for `idx1`
    /// offsets); 0 when the file has no `movi` list.
    pub movi_offset: u64,
    /// Base chosen to resolve `idx1` offsets: `movi` fourcc, `movi` data,
    /// `LIST` header, or 0 for absolute offsets.
    pub index_base: u64,
    /// Absolute offset of the `idx1` chunk, when present.
    pub index_offset: Option<u64>,
}

impl<'a> Movie<'a> {
    /// Parses a complete RIFF/AVI buffer.
    pub fn open(data: &'a [u8]) -> Result<Movie<'a>> {
        if data.len() < 12 {
            return Err(Error::NotAvi);
        }
        if &data[0..4] == CHUNK_RF64 {
            if &data[8..12] == FORM_AVI || &data[8..12] == FORM_AVIX {
                return Err(Error::Unsupported("RF64 64-bit RIFF"));
            }
            return Err(Error::NotAvi);
        }
        if &data[0..4] != CHUNK_RIFF {
            return Err(Error::NotAvi);
        }
        let form = [data[8], data[9], data[10], data[11]];
        if form == FORM_AVIX {
            return Err(Error::Unsupported("OpenDML AVIX segments"));
        }
        if form != FORM_AVI {
            return Err(Error::NotAvi);
        }
        let riff_size = u32_le(data, 4) as usize;
        if riff_size < 4 {
            return Err(Error::Malformed("RIFF chunk is shorter than its form type"));
        }
        let end = 8usize
            .checked_add(riff_size)
            .ok_or(Error::Truncated("RIFF payload"))?;
        if end > data.len() {
            return Err(Error::Truncated("RIFF payload"));
        }
        // An OpenDML file appends one or more `RIFF 'AVIX'` segments after
        // the first RIFF.  This parser does not stitch those segments.
        if end + 12 <= data.len()
            && &data[end..end + 4] == CHUNK_RIFF
            && &data[end + 8..end + 12] == FORM_AVIX
        {
            return Err(Error::Unsupported("OpenDML AVIX segments"));
        }

        let mut hdrl: Option<Chunk<'a>> = None;
        let mut movi_lists: Vec<Chunk<'a>> = Vec::new();
        let mut index: Vec<IndexEntry> = Vec::new();
        let mut index_offset: Option<u64> = None;
        let mut pos = 12usize;
        while let Some(c) = next_chunk(data, pos, end)? {
            pos = c.next;
            if c.id == CHUNK_LIST {
                if c.payload.len() < 4 {
                    return Err(Error::Malformed("LIST payload shorter than form type"));
                }
                let form = [c.payload[0], c.payload[1], c.payload[2], c.payload[3]];
                if form == FORM_HDRL && hdrl.is_none() {
                    hdrl = Some(c);
                } else if form == FORM_MOVI {
                    movi_lists.push(c);
                }
            } else if c.id == CHUNK_IDX1 {
                if index_offset.is_none() {
                    index_offset = Some(c.offset as u64);
                }
                index.extend(parse_index(c.payload)?);
            } else if c.id == CHUNK_INDX || is_opendml_ix(c.id) {
                return Err(Error::Unsupported("OpenDML extended index (indx/ix##)"));
            }
        }

        let hdrl = hdrl.ok_or(Error::Malformed("AVI has no hdrl list"))?;
        let (header, tracks, open_dml_frames) = parse_hdrl(data, &hdrl)?;

        let mut raw_chunks: Vec<RawSampleChunk> = Vec::new();
        let mut movi_offset = 0usize;
        let mut movi_data_offset = 0usize;
        let mut movi_list_offset = 0usize;
        if let Some(first) = movi_lists.first() {
            movi_offset = first.payload_offset;
            movi_data_offset = first.payload_offset + 4;
            movi_list_offset = first.offset;
        }
        for list in &movi_lists {
            if list.payload.len() < 4 {
                return Err(Error::Malformed("LIST payload shorter than form type"));
            }
            let start = list.payload_offset + 4;
            walk_movi(data, start, list.payload_end, 0, &tracks, &mut raw_chunks)?;
        }

        let mut keyframes: Vec<Option<bool>> = vec![None; raw_chunks.len()];
        let mut index_base = movi_offset as u64;
        if !index.is_empty() && !raw_chunks.is_empty() {
            index_base = apply_index(
                &index,
                &raw_chunks,
                movi_offset,
                movi_data_offset,
                movi_list_offset,
                &mut keyframes,
            );
        }

        let mut clocks: Vec<Clock> = tracks.iter().map(Clock::new).collect();
        let mut samples = Vec::with_capacity(raw_chunks.len());
        for (i, raw) in raw_chunks.iter().enumerate() {
            let track_index = raw.stream as usize;
            let clock = &mut clocks[track_index];
            let (pts_ns, duration_ns) = clock.next(raw.size);
            let keyframe = keyframes[i].unwrap_or(true);
            samples.push(Sample {
                track: track_index,
                stream_number: raw.stream,
                data: &data[raw.payload_offset..raw.payload_offset + raw.size],
                pts_ns,
                duration_ns: Some(duration_ns),
                keyframe,
            });
        }

        Ok(Movie {
            header,
            open_dml_frames,
            tracks,
            samples,
            index,
            movi_offset: movi_offset as u64,
            index_base,
            index_offset,
        })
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

    /// Track index (into `tracks`) by stream number.
    pub fn track_index(&self, number: u32) -> Option<usize> {
        self.tracks.iter().position(|t| t.number == number)
    }

    /// First sample of `track` at or after `pts_ns`, preferring the smallest
    /// presentation timestamp (earliest in file order on ties).
    pub fn sample_at_or_after(&self, track: usize, pts_ns: i64) -> Option<usize> {
        self.samples
            .iter()
            .enumerate()
            .filter(|(_, s)| s.track == track && s.pts_ns >= pts_ns)
            .min_by_key(|(_, s)| s.pts_ns)
            .map(|(i, _)| i)
    }

    /// Samples belonging to `track`, in file order.
    pub fn track_samples(&self, track: usize) -> impl Iterator<Item = &Sample<'a>> {
        self.samples.iter().filter(move |s| s.track == track)
    }
}

/// A [`Movie`] that owns its input buffer (path-based counterpart of
/// [`Movie::open`], mirroring `oc_mkv::OwnedMovie` / `oc_mp4::open`).
#[allow(dead_code)] // `data` is read only through the borrowed Movie.
pub struct OwnedMovie {
    // Field order matters: `movie` (which borrows `data`) is dropped
    // before `data` itself.
    movie: Movie<'static>,
    data: Box<[u8]>,
}

impl OwnedMovie {
    /// Reads `path` and parses it as RIFF/AVI.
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
        Ok(OwnedMovie { movie, data: boxed })
    }

    pub fn movie(&self) -> &Movie<'_> {
        &self.movie
    }

    pub fn header(&self) -> &MainHeader {
        &self.movie.header
    }

    pub fn tracks(&self) -> &[Track<'_>] {
        &self.movie.tracks
    }

    pub fn samples(&self) -> &[Sample<'_>] {
        &self.movie.samples
    }

    pub fn index(&self) -> &[IndexEntry] {
        &self.movie.index
    }

    pub fn video_track(&self) -> Option<&Track<'_>> {
        self.movie.video_track()
    }

    pub fn audio_track(&self) -> Option<&Track<'_>> {
        self.movie.audio_track()
    }

    pub fn track_index(&self, number: u32) -> Option<usize> {
        self.movie.track_index(number)
    }

    pub fn sample_at_or_after(&self, track: usize, pts_ns: i64) -> Option<usize> {
        self.movie.sample_at_or_after(track, pts_ns)
    }

    pub fn track_samples(&self, track: usize) -> impl Iterator<Item = &Sample<'_>> {
        self.movie.track_samples(track)
    }
}

#[derive(Clone, Copy)]
struct Chunk<'a> {
    id: [u8; 4],
    offset: usize,
    payload_offset: usize,
    payload_end: usize,
    next: usize,
    payload: &'a [u8],
}

fn next_chunk<'a>(data: &'a [u8], pos: usize, end: usize) -> Result<Option<Chunk<'a>>> {
    if pos >= end {
        return Ok(None);
    }
    if pos + 8 > end {
        return Err(Error::Truncated("chunk header"));
    }
    let id = [data[pos], data[pos + 1], data[pos + 2], data[pos + 3]];
    let size = u32_le(data, pos + 4) as usize;
    let payload_offset = pos + 8;
    let payload_end = payload_offset
        .checked_add(size)
        .ok_or(Error::Truncated("chunk payload"))?;
    if payload_end > end {
        return Err(Error::Truncated("chunk payload"));
    }
    if payload_end > data.len() {
        return Err(Error::Truncated("chunk payload"));
    }
    let next = if size & 1 != 0 {
        if payload_end < end {
            payload_end + 1
        } else {
            end
        }
    } else {
        payload_end
    };
    if next > end || next > data.len() {
        return Err(Error::Truncated("chunk padding"));
    }
    Ok(Some(Chunk {
        id,
        offset: pos,
        payload_offset,
        payload_end,
        next,
        payload: &data[payload_offset..payload_end],
    }))
}

fn parse_hdrl<'a>(
    data: &'a [u8],
    chunk: &Chunk<'a>,
) -> Result<(MainHeader, Vec<Track<'a>>, Option<u32>)> {
    let mut pos = chunk.payload_offset + 4;
    let end = chunk.payload_end;
    let mut avih: Option<&'a [u8]> = None;
    let mut strl: Vec<Chunk<'a>> = Vec::new();
    let mut open_dml_frames: Option<u32> = None;
    while let Some(c) = next_chunk(data, pos, end)? {
        pos = c.next;
        if c.id == CHUNK_LIST {
            if c.payload.len() < 4 {
                return Err(Error::Malformed("LIST payload shorter than form type"));
            }
            let form = [c.payload[0], c.payload[1], c.payload[2], c.payload[3]];
            if form == FORM_STRL {
                strl.push(c);
            } else if form == FORM_ODML {
                let frames = parse_odml(data, &c)?;
                if frames.is_some() {
                    open_dml_frames = frames;
                }
            }
        } else if c.id == LIST_AVIH {
            if avih.is_none() {
                avih = Some(c.payload);
            }
        } else if c.id == CHUNK_INDX || is_opendml_ix(c.id) {
            return Err(Error::Unsupported("OpenDML extended index (indx/ix##)"));
        }
    }
    let avih = avih.ok_or(Error::Malformed("missing avih header"))?;
    let header = parse_avih(avih)?;
    let mut tracks: Vec<Track<'a>> = Vec::with_capacity(strl.len());
    for (i, stream) in strl.iter().enumerate() {
        tracks.push(parse_strl(data, i as u32, stream, &header)?);
    }
    Ok((header, tracks, open_dml_frames))
}

fn parse_avih(payload: &[u8]) -> Result<MainHeader> {
    if payload.len() < 56 {
        return Err(Error::Truncated("avih header"));
    }
    Ok(MainHeader {
        micro_sec_per_frame: u32_le(payload, 0),
        max_bytes_per_sec: u32_le(payload, 4),
        padding_granularity: u32_le(payload, 8),
        flags: u32_le(payload, 12),
        total_frames: u32_le(payload, 16),
        initial_frames: u32_le(payload, 20),
        streams: u32_le(payload, 24),
        suggested_buffer_size: u32_le(payload, 28),
        width: u32_le(payload, 32),
        height: u32_le(payload, 36),
        reserved: [
            u32_le(payload, 40),
            u32_le(payload, 44),
            u32_le(payload, 48),
            u32_le(payload, 52),
        ],
    })
}

fn parse_odml<'a>(data: &'a [u8], chunk: &Chunk<'a>) -> Result<Option<u32>> {
    let mut pos = chunk.payload_offset + 4;
    let end = chunk.payload_end;
    let mut frames = None;
    while let Some(c) = next_chunk(data, pos, end)? {
        pos = c.next;
        if c.id == LIST_DMLH {
            if c.payload.len() < 4 {
                return Err(Error::Truncated("dmlh chunk"));
            }
            frames = Some(u32_le(c.payload, 0));
        } else if c.id == CHUNK_INDX || is_opendml_ix(c.id) {
            return Err(Error::Unsupported("OpenDML extended index (indx/ix##)"));
        }
    }
    Ok(frames)
}

fn parse_strl<'a>(
    data: &'a [u8],
    number: u32,
    chunk: &Chunk<'a>,
    header: &MainHeader,
) -> Result<Track<'a>> {
    let mut pos = chunk.payload_offset + 4;
    let end = chunk.payload_end;
    let mut strh: Option<&'a [u8]> = None;
    let mut strf: Option<&'a [u8]> = None;
    let mut name = String::new();
    while let Some(c) = next_chunk(data, pos, end)? {
        pos = c.next;
        if c.id == LIST_STRH {
            if strh.is_none() {
                strh = Some(c.payload);
            }
        } else if c.id == LIST_STRF {
            if strf.is_none() {
                strf = Some(c.payload);
            }
        } else if c.id == LIST_STRN {
            let bytes = c.payload.strip_suffix(&[0]).unwrap_or(c.payload);
            name = String::from_utf8_lossy(bytes).into_owned();
        } else if c.id == CHUNK_INDX || is_opendml_ix(c.id) {
            return Err(Error::Unsupported("OpenDML extended index (indx/ix##)"));
        }
    }
    let strh = strh.ok_or(Error::Malformed("stream has no strh header"))?;
    // Older writers leave out `rcFrame`, the last eight bytes.
    if strh.len() < 48 {
        return Err(Error::Truncated("strh header"));
    }
    let fcc_type = [strh[0], strh[1], strh[2], strh[3]];
    let handler = [strh[4], strh[5], strh[6], strh[7]];
    let kind = match &fcc_type {
        b"vids" => TrackKind::Video,
        b"auds" => TrackKind::Audio,
        _ => TrackKind::Other,
    };
    let flags = u32_le(strh, 8);
    let scale = u32_le(strh, 20);
    let rate = u32_le(strh, 24);
    let start = u32_le(strh, 28);
    let length = u32_le(strh, 32);
    let sample_size = u32_le(strh, 44);
    let enabled = flags & AVISF_DISABLED == 0;

    let mut track = Track {
        number,
        kind,
        codec: Codec::UnknownVideo([0; 4]),
        codec_tag: String::new(),
        codec_id: String::new(),
        name,
        handler,
        enabled,
        flags,
        width: 0,
        height: 0,
        top_down: false,
        sample_rate: 0.0,
        channels: 0,
        bit_depth: 0,
        block_align: 0,
        format_tag: 0,
        fourcc: handler,
        scale,
        rate,
        start,
        length,
        sample_size,
        extradata: &[],
        format: &[],
    };

    match kind {
        TrackKind::Video => {
            let strf = strf.ok_or(Error::Malformed("video stream has no strf format"))?;
            parse_video_strf(strf, header, &mut track)?;
        }
        TrackKind::Audio => {
            let strf = strf.ok_or(Error::Malformed("audio stream has no strf format"))?;
            parse_audio_strf(strf, &mut track)?;
        }
        TrackKind::Other => {
            if let Some(strf) = strf {
                track.format = strf;
            }
        }
    }
    Ok(track)
}

fn parse_video_strf<'a>(strf: &'a [u8], header: &MainHeader, track: &mut Track<'a>) -> Result<()> {
    if strf.len() < 40 {
        return Err(Error::Truncated("video strf header"));
    }
    let bi_size = u32_le(strf, 0) as usize;
    let bi_width = i32_le(strf, 4);
    let bi_height = i32_le(strf, 8);
    let bit_count = u16_le(strf, 14);
    let compression = [strf[16], strf[17], strf[18], strf[19]];
    let tag = if compression != [0; 4] {
        compression
    } else if track.handler != [0; 4] {
        track.handler
    } else {
        compression
    };
    let codec = Codec::from_video_fourcc(tag);
    let codec_tag = if codec == Codec::RawVideo && compression == [0; 4] {
        "BI_RGB".to_string()
    } else {
        fourcc_string(tag)
    };
    let width = if bi_width != 0 {
        bi_width.unsigned_abs()
    } else {
        header.width
    };
    let height = if bi_height != 0 {
        bi_height.unsigned_abs()
    } else {
        header.height
    };
    track.codec = codec;
    track.codec_id = codec_tag.clone();
    track.codec_tag = codec_tag;
    track.width = width;
    track.height = height;
    track.top_down = bi_height < 0;
    track.bit_depth = bit_count as u32;
    track.fourcc = compression;
    track.format = strf;
    track.extradata = video_extradata(strf, bi_size);
    Ok(())
}

fn video_extradata(strf: &[u8], bi_size: usize) -> &[u8] {
    if strf.len() <= 40 {
        return &[];
    }
    let tail = &strf[40..];
    // FFmpeg and other AVI muxers append codec private data after the
    // 40-byte BITMAPINFOHEADER, sometimes counting it in `biSize` and
    // sometimes leaving `biSize` at 40.  A BITMAPV4/V5 header instead grows
    // the fixed structure itself; in that case the codec data starts at
    // `biSize`.
    let annex_b = tail.len() >= 3
        && ((tail[0] == 0 && tail[1] == 0 && tail[2] == 1)
            || (tail.len() >= 4 && tail[0] == 0 && tail[1] == 0 && tail[2] == 0 && tail[3] == 1));
    let config_record = !tail.is_empty() && tail[0] == 1;
    if annex_b || config_record {
        return tail;
    }
    if bi_size > 40 && bi_size < strf.len() {
        return &strf[bi_size..];
    }
    tail
}

fn parse_audio_strf<'a>(strf: &'a [u8], track: &mut Track<'a>) -> Result<()> {
    if strf.len() < 16 {
        return Err(Error::Truncated("audio strf header"));
    }
    let raw_tag = u16_le(strf, 0);
    let channels = u16_le(strf, 2);
    let sample_rate = u32_le(strf, 4);
    let block_align = u16_le(strf, 12);
    let bits = u16_le(strf, 14);
    let mut extra: &[u8] = &[];
    if strf.len() >= 18 {
        let cb_size = u16_le(strf, 16) as usize;
        let available = &strf[18..];
        let take = if cb_size == 0 {
            available.len()
        } else {
            cb_size.min(available.len())
        };
        extra = &available[..take];
    }
    let mut effective_tag = raw_tag;
    let mut extradata = extra;
    if raw_tag == 0xFFFE {
        if extra.len() < 22 {
            return Err(Error::Malformed("WAVE_FORMAT_EXTENSIBLE is too short"));
        }
        effective_tag = sub_format(extra).ok_or(Error::Malformed(
            "unsupported WAVE_FORMAT_EXTENSIBLE sub-format GUID",
        ))?;
        extradata = &extra[22..];
    }
    let codec = Codec::from_audio_format(effective_tag);
    let codec_tag = if raw_tag == 0xFFFE {
        format!("EXTENSIBLE({})", audio_tag_name(effective_tag))
    } else {
        audio_tag_name(raw_tag)
    };
    track.codec = codec;
    track.codec_id = codec_tag.clone();
    track.codec_tag = codec_tag;
    track.sample_rate = sample_rate as f64;
    track.channels = channels as u32;
    track.bit_depth = bits as u32;
    track.block_align = block_align;
    track.format_tag = raw_tag;
    track.fourcc = [raw_tag as u8, (raw_tag >> 8) as u8, 0, 0];
    track.format = strf;
    track.extradata = extradata;
    Ok(())
}

/// The format tag that the GUID in `WAVE_FORMAT_EXTENSIBLE` stands for, by what comes
/// after the common fields.
fn sub_format(extra: &[u8]) -> Option<u16> {
    // The first two GUID bytes carry the sub-format tag; the remaining
    // 14 bytes are the fixed KSDATAFORMAT_SUBTYPE tail shared by the
    // standard formats (same check as oc-wav).
    const SUBFORMAT_TAIL: [u8; 14] = [
        0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
    ];
    // E-AC-3 has no tag, but its frames say that they are not AC-3.
    const EAC3: [u8; 16] = [
        0xaf, 0x87, 0xfb, 0xa7, 0x02, 0x2d, 0xfb, 0x42, 0xa4, 0xd4, 0x05, 0xcd, 0x93, 0x84, 0x3b,
        0xdd,
    ];
    let guid = extra.get(6..22)?;
    match guid {
        _ if guid == EAC3 => Some(0x2000),
        _ if guid[2..] == SUBFORMAT_TAIL => Some(u16_le(guid, 0)),
        _ => None,
    }
}

fn audio_tag_name(tag: u16) -> String {
    match tag {
        0x0001 => "PCM".to_string(),
        0x0002 => "ADPCM".to_string(),
        0x0003 => "IEEE_FLOAT".to_string(),
        0x0006 => "ALAW".to_string(),
        0x0007 => "MULAW".to_string(),
        0x0050 => "MPEG".to_string(),
        0x0055 => "MP3".to_string(),
        0x00FF => "AAC".to_string(),
        0x2000 => "AC3".to_string(),
        0x2001 => "DTS".to_string(),
        0xF1AC => "FLAC".to_string(),
        other => format!("0x{other:04X}"),
    }
}

fn parse_index(payload: &[u8]) -> Result<Vec<IndexEntry>> {
    if payload.len() % 16 != 0 {
        return Err(Error::Malformed("idx1 size is not a multiple of 16"));
    }
    let mut out = Vec::with_capacity(payload.len() / 16);
    let mut pos = 0usize;
    while pos + 16 <= payload.len() {
        out.push(IndexEntry {
            chunk_id: [
                payload[pos],
                payload[pos + 1],
                payload[pos + 2],
                payload[pos + 3],
            ],
            flags: u32_le(payload, pos + 4),
            offset: u32_le(payload, pos + 8),
            size: u32_le(payload, pos + 12),
        });
        pos += 16;
    }
    Ok(out)
}

struct RawSampleChunk {
    stream: u32,
    id: [u8; 4],
    header_offset: usize,
    payload_offset: usize,
    size: usize,
}

/// Lists inside `movi`. Files have one level, the `rec ` groups.
const MAX_LIST_DEPTH: usize = 8;

fn walk_movi<'a>(
    data: &'a [u8],
    start: usize,
    end: usize,
    depth: usize,
    tracks: &[Track<'a>],
    out: &mut Vec<RawSampleChunk>,
) -> Result<()> {
    let mut pos = start;
    while let Some(c) = next_chunk(data, pos, end)? {
        pos = c.next;
        if c.id == CHUNK_LIST {
            if c.payload.len() < 4 {
                return Err(Error::Malformed("LIST payload shorter than form type"));
            }
            let form = [c.payload[0], c.payload[1], c.payload[2], c.payload[3]];
            if form == FORM_REC || form == FORM_MOVI {
                if depth == MAX_LIST_DEPTH {
                    return Err(Error::Malformed("movi lists nested too deep"));
                }
                walk_movi(data, c.payload_offset + 4, c.payload_end, depth + 1, tracks, out)?;
            }
        } else if c.id == CHUNK_INDX || is_opendml_ix(c.id) {
            return Err(Error::Unsupported("OpenDML extended index (indx/ix##)"));
        } else if c.id == CHUNK_JUNK || c.id == CHUNK_PAD {
            // padding
        } else if c.id[0].is_ascii_digit() && c.id[1].is_ascii_digit() {
            let stream = (c.id[0] - b'0') as u32 * 10 + (c.id[1] - b'0') as u32;
            let typ = [c.id[2], c.id[3]];
            if typ == *b"pc" {
                // Palette-change metadata chunk, not a sample.
                continue;
            }
            let track = tracks.get(stream as usize).ok_or(Error::Malformed(
                "movi chunk references a stream without a header",
            ))?;
            let is_sample = match track.kind {
                TrackKind::Video => typ == *b"db" || typ == *b"dc",
                TrackKind::Audio => typ == *b"wb",
                TrackKind::Other => true,
            };
            if !is_sample {
                return Err(Error::Malformed(
                    "movi chunk type does not match its stream kind",
                ));
            }
            out.push(RawSampleChunk {
                stream,
                id: c.id,
                header_offset: c.offset,
                payload_offset: c.payload_offset,
                size: c.payload.len(),
            });
        }
        // Non-stream chunks (JUNK, PAD, metadata, unknown) are ignored.
    }
    Ok(())
}

fn is_opendml_ix(id: [u8; 4]) -> bool {
    id[0] == b'i' && id[1] == b'x' && id[2].is_ascii_digit() && id[3].is_ascii_digit()
}

fn apply_index(
    entries: &[IndexEntry],
    chunks: &[RawSampleChunk],
    movi_fourcc: usize,
    movi_data: usize,
    movi_list: usize,
    keyframes: &mut [Option<bool>],
) -> u64 {
    let mut by_offset: HashMap<usize, usize> = HashMap::with_capacity(chunks.len());
    for (i, c) in chunks.iter().enumerate() {
        by_offset.insert(c.header_offset, i);
    }
    let candidates: [usize; 4] = [movi_fourcc, movi_data, movi_list, 0];
    let mut best_base = movi_fourcc;
    let mut best_score = 0usize;
    for &base in &candidates {
        let mut score = 0usize;
        for e in entries.iter().filter(|e| !e.is_list()) {
            let Some(abs) = base.checked_add(e.offset as usize) else {
                continue;
            };
            if let Some(&idx) = by_offset.get(&abs) {
                if chunks[idx].id == e.chunk_id {
                    score += 1;
                }
            }
        }
        if score > best_score {
            best_score = score;
            best_base = base;
        }
    }
    if best_score > 0 {
        for e in entries.iter().filter(|e| !e.is_list()) {
            let Some(abs) = best_base.checked_add(e.offset as usize) else {
                continue;
            };
            if let Some(&idx) = by_offset.get(&abs) {
                if chunks[idx].id == e.chunk_id {
                    keyframes[idx] = Some(e.is_keyframe());
                }
            }
        }
    } else {
        // No offset base lined up exactly; fall back to the index's chunk
        // order, which is how sequential writers emit idx1.
        let mut cursor = 0usize;
        for e in entries.iter().filter(|e| !e.is_list()) {
            while cursor < chunks.len() && chunks[cursor].id != e.chunk_id {
                cursor += 1;
            }
            if cursor >= chunks.len() {
                break;
            }
            keyframes[cursor] = Some(e.is_keyframe());
            cursor += 1;
        }
    }
    best_base as u64
}

#[derive(Clone, Copy)]
struct Clock {
    kind: TrackKind,
    scale: u128,
    rate: u128,
    sample_size: u128,
    /// Whole ticks elapsed (video frames, or chunks for variable-size audio).
    ticks: u128,
    /// Whole sample bytes elapsed for fixed-size audio samples.
    bytes: u128,
}

impl Clock {
    fn new(track: &Track<'_>) -> Clock {
        Clock {
            kind: track.kind,
            scale: track.scale as u128,
            rate: track.rate as u128,
            sample_size: track.sample_size as u128,
            ticks: track.start as u128,
            bytes: 0,
        }
    }

    fn next(&mut self, chunk_size: usize) -> (i64, u64) {
        if self.rate == 0 || self.scale == 0 {
            return (0, 0);
        }
        const NS: u128 = 1_000_000_000;
        match self.kind {
            TrackKind::Audio if self.sample_size > 0 => {
                let ticks_num = self
                    .ticks
                    .saturating_mul(self.sample_size)
                    .saturating_add(self.bytes);
                let den = self.sample_size.saturating_mul(self.rate);
                let pts = div_round(ticks_num.saturating_mul(self.scale).saturating_mul(NS), den);
                let dur = div_round(
                    (chunk_size as u128)
                        .saturating_mul(self.scale)
                        .saturating_mul(NS),
                    den,
                );
                self.bytes = self.bytes.saturating_add(chunk_size as u128);
                (pts_ns(pts), dur)
            }
            _ => {
                let pts = ticks_to_ns(self.ticks, self.scale, self.rate);
                let dur = ticks_to_ns(1, self.scale, self.rate);
                self.ticks = self.ticks.saturating_add(1);
                (pts_ns(pts), dur)
            }
        }
    }
}

fn div_round(num: u128, den: u128) -> u64 {
    if den == 0 {
        return 0;
    }
    let value = num.saturating_add(den / 2) / den;
    value.min(u64::MAX as u128) as u64
}

fn ticks_to_ns(ticks: u128, scale: u128, rate: u128) -> u64 {
    if rate == 0 {
        return 0;
    }
    let num = ticks
        .saturating_mul(scale)
        .saturating_mul(1_000_000_000u128);
    div_round(num, rate)
}

fn pts_ns(value: u64) -> i64 {
    value.min(i64::MAX as u64) as i64
}

fn fourcc_string(tag: [u8; 4]) -> String {
    let mut out = String::with_capacity(4);
    for &b in &tag {
        if (0x20..=0x7e).contains(&b) {
            out.push(b as char);
        } else {
            out.push('?');
        }
    }
    out.trim_end().to_string()
}

fn u16_le(data: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([data[off], data[off + 1]])
}

fn u32_le(data: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

fn i32_le(data: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_u16(out: &mut Vec<u8>, value: u16) {
        out.extend_from_slice(&value.to_le_bytes());
    }

    fn put_u32(out: &mut Vec<u8>, value: u32) {
        out.extend_from_slice(&value.to_le_bytes());
    }

    fn chunk(id: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + payload.len() + 1);
        out.extend_from_slice(id);
        put_u32(&mut out, payload.len() as u32);
        out.extend_from_slice(payload);
        if payload.len() & 1 != 0 {
            out.push(0);
        }
        out
    }

    fn list(form: &[u8; 4], children: &[u8]) -> Vec<u8> {
        let mut payload = Vec::with_capacity(4 + children.len());
        payload.extend_from_slice(form);
        payload.extend_from_slice(children);
        chunk(b"LIST", &payload)
    }

    fn riff(chunks: &[u8]) -> Vec<u8> {
        let mut body = Vec::with_capacity(4 + chunks.len());
        body.extend_from_slice(b"AVI ");
        body.extend_from_slice(chunks);
        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(b"RIFF");
        put_u32(&mut out, body.len() as u32);
        out.extend_from_slice(&body);
        out
    }

    fn avih(streams: u32, width: u32, height: u32, total_frames: u32) -> Vec<u8> {
        let mut p = Vec::new();
        put_u32(&mut p, 200_000);
        put_u32(&mut p, 0);
        put_u32(&mut p, 0);
        put_u32(&mut p, AVIF_HASINDEX);
        put_u32(&mut p, total_frames);
        put_u32(&mut p, 0);
        put_u32(&mut p, streams);
        put_u32(&mut p, 0);
        put_u32(&mut p, width);
        put_u32(&mut p, height);
        for _ in 0..4 {
            put_u32(&mut p, 0);
        }
        chunk(b"avih", &p)
    }

    #[allow(clippy::too_many_arguments)]
    fn strh(
        fcc_type: &[u8; 4],
        handler: [u8; 4],
        scale: u32,
        rate: u32,
        length: u32,
        sample_size: u32,
        width: u16,
        height: u16,
    ) -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(fcc_type);
        p.extend_from_slice(&handler);
        put_u32(&mut p, 0); // flags
        put_u16(&mut p, 0); // priority
        put_u16(&mut p, 0); // language
        put_u32(&mut p, 0); // initial frames
        put_u32(&mut p, scale);
        put_u32(&mut p, rate);
        put_u32(&mut p, 0); // start
        put_u32(&mut p, length);
        put_u32(&mut p, 0);
        put_u32(&mut p, 0);
        put_u32(&mut p, sample_size);
        put_u16(&mut p, 0);
        put_u16(&mut p, 0);
        put_u16(&mut p, width);
        put_u16(&mut p, height);
        chunk(b"strh", &p)
    }

    fn video_strf(width: i32, height: i32, compression: &[u8; 4], extra: &[u8]) -> Vec<u8> {
        let mut p = Vec::new();
        put_u32(&mut p, 40 + extra.len() as u32);
        p.extend_from_slice(&width.to_le_bytes());
        p.extend_from_slice(&height.to_le_bytes());
        put_u16(&mut p, 1);
        put_u16(&mut p, 24);
        p.extend_from_slice(compression);
        put_u32(&mut p, 0);
        for _ in 0..4 {
            put_u32(&mut p, 0);
        }
        p.extend_from_slice(extra);
        chunk(b"strf", &p)
    }

    fn audio_strf(
        tag: u16,
        channels: u16,
        rate: u32,
        bits: u16,
        block_align: u16,
        extra: &[u8],
    ) -> Vec<u8> {
        let mut p = Vec::new();
        put_u16(&mut p, tag);
        put_u16(&mut p, channels);
        put_u32(&mut p, rate);
        put_u32(&mut p, rate * block_align as u32);
        put_u16(&mut p, block_align);
        put_u16(&mut p, bits);
        if !extra.is_empty() || tag != 1 {
            put_u16(&mut p, extra.len() as u16);
            p.extend_from_slice(extra);
        }
        chunk(b"strf", &p)
    }

    fn strl(children: &[u8]) -> Vec<u8> {
        list(b"strl", children)
    }

    fn idx1(entries: &[([u8; 4], u32, u32, u32)]) -> Vec<u8> {
        let mut p = Vec::new();
        for &(id, flags, offset, size) in entries {
            p.extend_from_slice(&id);
            put_u32(&mut p, flags);
            put_u32(&mut p, offset);
            put_u32(&mut p, size);
        }
        chunk(b"idx1", &p)
    }

    fn hdrl(header: &[u8], streams: &[Vec<u8>]) -> Vec<u8> {
        let mut children = Vec::new();
        children.extend_from_slice(header);
        for s in streams {
            children.extend_from_slice(s);
        }
        list(b"hdrl", &children)
    }

    #[test]
    fn a_stream_header_may_lack_its_rectangle() {
        let file = simple_avi_video(b"MJPG", &[b"one", b"two"]);
        let at = file.windows(4).position(|name| name == b"strh").unwrap();
        // What is left of the rectangle becomes a chunk to skip.
        let mut short = file.clone();
        short[at + 4..at + 8].copy_from_slice(&48u32.to_le_bytes());
        short[at + 56..at + 64].copy_from_slice(b"JUNK\0\0\0\0");
        let (movie, whole) = (Movie::open(&short).unwrap(), Movie::open(&file).unwrap());
        assert_eq!(movie.samples.len(), 2);
        assert_eq!((movie.tracks[0].length, movie.tracks[0].sample_size), (2, 0));
        assert_eq!(movie.samples[1].data, whole.samples[1].data);
        short[at + 4..at + 8].copy_from_slice(&47u32.to_le_bytes());
        assert!(Movie::open(&short).is_err());
    }

    fn simple_avi_video(compression: &[u8; 4], frames: &[&[u8]]) -> Vec<u8> {
        let vstrl = strl(
            &[
                strh(
                    b"vids",
                    *compression,
                    1,
                    5,
                    frames.len() as u32,
                    0,
                    128,
                    128,
                ),
                video_strf(128, 128, compression, &[]),
            ]
            .concat(),
        );
        let movi_children: Vec<u8> = frames.iter().flat_map(|f| chunk(b"00dc", f)).collect();
        let movi = list(b"movi", &movi_children);
        let mut prefix = Vec::new();
        prefix.extend_from_slice(&hdrl(&avih(1, 128, 128, frames.len() as u32), &[vstrl]));
        prefix.extend_from_slice(&movi);
        riff(&prefix)
    }

    #[test]
    fn detects_avi_and_rejects_other_riff_forms() {
        let avi = simple_avi_video(b"H264", &[b"a"]);
        assert!(is_avi(&avi));
        assert!(!is_avi(b"RIFF\x00\x00\x00\x00WAVEfmt "));
        assert!(!is_avi(b"not an avi"));
        let mut wave = avi.clone();
        wave[8..12].copy_from_slice(b"WAVE");
        assert!(!is_avi(&wave));
        assert_eq!(Movie::open(&wave).unwrap_err(), Error::NotAvi);
        assert_eq!(Movie::open(b"not an avi").unwrap_err(), Error::NotAvi);
    }

    #[test]
    fn parses_hdrl_movi_and_video_track() {
        let avi = simple_avi_video(b"H264", &[b"frame0", b"frame1"]);
        let movie = Movie::open(&avi).unwrap();
        assert_eq!(movie.header.streams, 1);
        assert_eq!(movie.header.width, 128);
        assert_eq!(movie.header.height, 128);
        assert_eq!(movie.header.total_frames, 2);
        assert_eq!(movie.tracks.len(), 1);
        let track = movie.video_track().unwrap();
        assert_eq!(track.kind, TrackKind::Video);
        assert_eq!(track.codec, Codec::Avc);
        assert_eq!(track.codec.name(), "avc");
        assert_eq!(track.codec_tag, "H264");
        assert_eq!((track.width, track.height), (128, 128));
        assert_eq!(track.fps(), 5.0);
        assert_eq!(track.duration_ns(), 400_000_000);
        assert_eq!(movie.samples.len(), 2);
        assert_eq!(movie.samples[0].data, b"frame0");
        assert_eq!(movie.samples[1].data, b"frame1");
        assert_eq!(movie.samples[0].pts_ns, 0);
        assert_eq!(movie.samples[1].pts_ns, 200_000_000);
        assert_eq!(movie.samples[0].duration_ns, Some(200_000_000));
        assert!(movie.samples.iter().all(|s| s.keyframe));
        assert!(movie.audio_track().is_none());
        let raw = OwnedMovie::open(avi).unwrap();
        assert_eq!(raw.video_track().unwrap().codec, Codec::Avc);
        assert_eq!(raw.samples()[1].data, b"frame1");
    }

    #[test]
    fn parses_rec_lists_and_odd_chunk_padding() {
        let vstrl = strl(
            &[
                strh(b"vids", *b"H264", 1, 5, 2, 0, 64, 48),
                video_strf(64, 48, b"H264", &[]),
            ]
            .concat(),
        );
        let astrl = strl(
            &[
                strh(b"auds", [1, 0, 0, 0], 1, 8000, 4, 2, 0, 0),
                audio_strf(1, 1, 8000, 16, 2, &[]),
            ]
            .concat(),
        );
        let rec = list(
            b"rec ",
            &[
                chunk(b"00dc", b"abc"), // odd, padded
                chunk(b"01wb", &[1, 2, 3, 4]),
                chunk(b"00dc", b"def"),
            ]
            .concat(),
        );
        let movi = list(b"movi", &rec);
        let mut body = hdrl(&avih(2, 64, 48, 2), &[vstrl, astrl]);
        body.extend_from_slice(&movi);
        let avi = riff(&body);
        let movie = Movie::open(&avi).unwrap();
        assert_eq!(movie.tracks.len(), 2);
        assert_eq!(movie.samples.len(), 3);
        assert_eq!(movie.samples[0].track, 0);
        assert_eq!(movie.samples[0].data, b"abc");
        assert_eq!(movie.samples[1].track, 1);
        assert_eq!(movie.samples[1].data, &[1, 2, 3, 4]);
        assert_eq!(movie.samples[2].track, 0);
        assert_eq!(movie.samples[2].data, b"def");
        assert_eq!(movie.track_samples(0).count(), 2);
        assert_eq!(movie.track_samples(1).count(), 1);
        let audio = movie.audio_track().unwrap();
        assert_eq!(audio.codec, Codec::Pcm);
        assert_eq!(audio.sample_rate, 8000.0);
        assert_eq!(audio.channels, 1);
        assert_eq!(audio.bit_depth, 16);
        // 4 bytes / 2-byte sample = 2 ticks at 1/8000 s.
        assert_eq!(movie.samples[1].duration_ns, Some(250_000));
    }

    #[test]
    fn idx1_resolves_offsets_and_keyframe_flags() {
        let vstrl = strl(
            &[
                strh(b"vids", *b"H264", 1, 5, 3, 0, 16, 16),
                video_strf(16, 16, b"H264", &[]),
            ]
            .concat(),
        );
        let movi_children = [
            chunk(b"00dc", b"101"),
            chunk(b"00dc", b"202"),
            chunk(b"00dc", b"303"),
        ]
        .concat();
        let movi = list(b"movi", &movi_children);
        // Offsets relative to the 'movi' fourcc: first chunk at +4.
        // Chunk 0: header 4..12, payload 3 bytes + 1 pad => next at 4+8+4=16.
        let idx = idx1(&[
            (*b"00dc", AVIIF_KEYFRAME, 4, 3),
            (*b"00dc", 0, 16, 3),
            (*b"00dc", AVIIF_KEYFRAME, 28, 3),
        ]);
        let mut body = hdrl(&avih(1, 16, 16, 3), &[vstrl.clone()]);
        body.extend_from_slice(&movi);
        body.extend_from_slice(&idx);
        let avi = riff(&body);
        let movie = Movie::open(&avi).unwrap();
        assert_eq!(movie.index.len(), 3);
        assert_eq!(movie.index_base, movie.movi_offset);
        assert_eq!(movie.samples.len(), 3);
        assert!(movie.samples[0].keyframe);
        assert!(!movie.samples[1].keyframe);
        assert!(movie.samples[2].keyframe);
        // The same index with offsets relative to movi data (base +4) and
        // absolute offsets should resolve identically.
        let idx_data_base = idx1(&[
            (*b"00dc", AVIIF_KEYFRAME, 0, 3),
            (*b"00dc", 0, 12, 3),
            (*b"00dc", AVIIF_KEYFRAME, 24, 3),
        ]);
        let mut body2 = hdrl(&avih(1, 16, 16, 3), &[vstrl]);
        body2.extend_from_slice(&movi);
        body2.extend_from_slice(&idx_data_base);
        let avi2 = riff(&body2);
        let movie2 = Movie::open(&avi2).unwrap();
        assert_eq!(movie2.index_base, movie2.movi_offset + 4);
        assert!(movie2.samples[0].keyframe);
        assert!(!movie2.samples[1].keyframe);
        assert!(movie2.samples[2].keyframe);
    }

    #[test]
    fn index_falls_back_to_chunk_order_when_offsets_do_not_line_up() {
        let vstrl = strl(
            &[
                strh(b"vids", *b"H264", 1, 5, 2, 0, 16, 16),
                video_strf(16, 16, b"H264", &[]),
            ]
            .concat(),
        );
        let movi = list(
            b"movi",
            &[chunk(b"00dc", b"aaa"), chunk(b"00dc", b"bbb")].concat(),
        );
        let idx = idx1(&[(*b"00dc", AVIIF_KEYFRAME, 9999, 3), (*b"00dc", 0, 12345, 3)]);
        let mut body = hdrl(&avih(1, 16, 16, 2), &[vstrl]);
        body.extend_from_slice(&movi);
        body.extend_from_slice(&idx);
        let avi = riff(&body);
        let movie = Movie::open(&avi).unwrap();
        assert!(movie.samples[0].keyframe);
        assert!(!movie.samples[1].keyframe);
    }

    #[test]
    fn audio_timebases_match_avi_stream_headers() {
        let astrl = strl(
            &[
                strh(b"auds", [1, 0, 0, 0], 32, 1225, 2, 0, 0, 0),
                audio_strf(0x55, 1, 44100, 0, 0, &[0u8; 12]),
            ]
            .concat(),
        );
        let aacstrl = strl(
            &[
                strh(b"auds", [1, 0, 0, 0], 8, 375, 2, 0, 0, 0),
                audio_strf(0x00FF, 1, 48000, 16, 0, &[0x11, 0x88, 0x56, 0xe5, 0]),
            ]
            .concat(),
        );
        let movi = list(
            b"movi",
            &[
                chunk(b"00wb", b"mp3-frame"),
                chunk(b"01wb", b"aac-frame"),
                chunk(b"00wb", b"mp3-fram2"),
            ]
            .concat(),
        );
        let mut body = hdrl(&avih(2, 0, 0, 0), &[astrl, aacstrl]);
        body.extend_from_slice(&movi);
        let avi = riff(&body);
        let movie = Movie::open(&avi).unwrap();
        let mp3 = &movie.tracks[0];
        assert_eq!(mp3.codec, Codec::Mp3);
        assert_eq!(mp3.codec_tag, "MP3");
        assert_eq!(mp3.sample_rate, 44100.0);
        assert!(mp3.extradata.len() == 12);
        let aac = &movie.tracks[1];
        assert_eq!(aac.codec, Codec::Aac);
        assert_eq!(aac.codec_tag, "AAC");
        assert_eq!(aac.extradata, &[0x11, 0x88, 0x56, 0xe5, 0]);
        let s0 = movie.samples[0];
        let s1 = movie.samples[1];
        let s2 = movie.samples[2];
        assert_eq!(s0.pts_ns, 0);
        assert_eq!(s0.duration_ns, Some(26_122_449));
        assert_eq!(s1.pts_ns, 0);
        assert_eq!(s1.duration_ns, Some(21_333_333));
        assert_eq!(s2.pts_ns, 26_122_449);
    }

    #[test]
    fn pcm_timing_accumulates_bytes_without_drift() {
        let astrl = strl(
            &[
                strh(b"auds", [1, 0, 0, 0], 1, 44100, 3, 2, 0, 0),
                audio_strf(1, 1, 44100, 16, 2, &[]),
            ]
            .concat(),
        );
        let movi = list(
            b"movi",
            &[
                chunk(b"00wb", &vec![0u8; 2048]),
                chunk(b"00wb", &vec![0u8; 2048]),
                chunk(b"00wb", &vec![0u8; 100]),
            ]
            .concat(),
        );
        let mut body = hdrl(&avih(1, 0, 0, 0), &[astrl]);
        body.extend_from_slice(&movi);
        let avi = riff(&body);
        let movie = Movie::open(&avi).unwrap();
        let s = &movie.samples;
        assert_eq!(s[0].pts_ns, 0);
        assert_eq!(s[0].duration_ns, Some(23_219_955));
        assert_eq!(s[1].pts_ns, 23_219_955);
        assert_eq!(s[2].pts_ns, 46_439_909);
        assert_eq!(s[2].duration_ns, Some(1_133_787));
    }

    #[test]
    fn extracts_annex_b_video_and_audio_extradata() {
        let extra = [0u8, 0, 0, 1, 0x67, 0x42, 0x00, 0x1e];
        let strf = video_strf(320, -240, b"h264", &extra);
        let vstrl = strl(&[strh(b"vids", *b"h264", 1, 30, 1, 0, 320, 240), strf].concat());
        let astrl = strl(
            &[
                strh(b"auds", [0x55, 0, 0, 0], 32, 1225, 1, 0, 0, 0),
                audio_strf(0x55, 1, 44100, 0, 0, &[1, 2, 3, 4]),
            ]
            .concat(),
        );
        let avi = riff(&hdrl(&avih(2, 320, 240, 1), &[vstrl, astrl]));
        let movie = Movie::open(&avi).unwrap();
        let video = movie.video_track().unwrap();
        assert_eq!(video.codec, Codec::Avc);
        assert_eq!(video.extradata, &extra);
        assert_eq!((video.width, video.height), (320, 240));
        assert!(video.top_down);
        let audio = movie.audio_track().unwrap();
        assert_eq!(audio.extradata, &[1, 2, 3, 4]);
    }

    #[test]
    fn wave_format_extensible_resolves_pcm_subformat() {
        let mut extra = Vec::new();
        put_u16(&mut extra, 16); // valid bits
        put_u32(&mut extra, 1); // channel mask
        put_u16(&mut extra, 1); // PCM subformat
        extra.extend_from_slice(&[
            0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
        ]);
        let astrl = strl(
            &[
                strh(b"auds", [0xFE, 0xFF, 0, 0], 1, 48000, 1, 4, 0, 0),
                audio_strf(0xFFFE, 2, 48000, 16, 4, &extra),
            ]
            .concat(),
        );
        let avi = riff(&hdrl(&avih(1, 0, 0, 0), &[astrl]));
        let movie = Movie::open(&avi).unwrap();
        let track = movie.audio_track().unwrap();
        assert_eq!(track.codec, Codec::Pcm);
        assert_eq!(track.format_tag, 0xFFFE);
        assert!(track.codec_tag.starts_with("EXTENSIBLE"));
        assert_eq!(track.inner_format_tag(), 1);
        // MEDIASUBTYPE_DOLBY_DDPLUS.
        let mut eac3 = extra.clone();
        eac3[6..].copy_from_slice(&0xA7FB_87AF_2D02_42FB_A4D4_05CD_9384_3BDDu128.to_be_bytes());
        eac3[6..14].copy_from_slice(&[0xaf, 0x87, 0xfb, 0xa7, 0x02, 0x2d, 0xfb, 0x42]);
        assert_eq!(sub_format(&eac3), Some(0x2000));

        let mut bad_extra = extra.clone();
        bad_extra[8] ^= 0xff;
        let bad_strl = strl(
            &[
                strh(b"auds", [0xFE, 0xFF, 0, 0], 1, 48000, 1, 4, 0, 0),
                audio_strf(0xFFFE, 2, 48000, 16, 4, &bad_extra),
            ]
            .concat(),
        );
        let bad_avi = riff(&hdrl(&avih(1, 0, 0, 0), &[bad_strl]));
        assert_eq!(
            Movie::open(&bad_avi).unwrap_err(),
            Error::Malformed("unsupported WAVE_FORMAT_EXTENSIBLE sub-format GUID")
        );
    }

    #[test]
    fn rejects_opendml_rf64_and_malformed_inputs_by_name() {
        let avi = simple_avi_video(b"H264", &[b"x"]);
        let mut rf64 = avi.clone();
        rf64[0..4].copy_from_slice(b"RF64");
        assert_eq!(
            Movie::open(&rf64).unwrap_err(),
            Error::Unsupported("RF64 64-bit RIFF")
        );
        let mut avix = avi.clone();
        avix[8..12].copy_from_slice(b"AVIX");
        assert_eq!(
            Movie::open(&avix).unwrap_err(),
            Error::Unsupported("OpenDML AVIX segments")
        );
        let mut trailing = avi.clone();
        let mut segment = Vec::new();
        segment.extend_from_slice(b"RIFF");
        put_u32(&mut segment, 4);
        segment.extend_from_slice(b"AVIX");
        trailing.extend_from_slice(&segment);
        assert_eq!(
            Movie::open(&trailing).unwrap_err(),
            Error::Unsupported("OpenDML AVIX segments")
        );
        // An OpenDML super index inside a stream list is refused by name.
        let vstrl = strl(
            &[
                strh(b"vids", *b"H264", 1, 5, 1, 0, 16, 16),
                video_strf(16, 16, b"H264", &[]),
                chunk(b"indx", &[0u8; 24]),
            ]
            .concat(),
        );
        let avi_indx = riff(&hdrl(&avih(1, 16, 16, 1), &[vstrl]));
        assert_eq!(
            Movie::open(&avi_indx).unwrap_err(),
            Error::Unsupported("OpenDML extended index (indx/ix##)")
        );
        // Truncated chunk payload.
        let mut truncated = avi.clone();
        truncated.truncate(truncated.len() - 2);
        assert!(matches!(Movie::open(&truncated), Err(Error::Truncated(_))));
        // Malformed idx1 length.
        let mut bad_idx = Vec::new();
        let vstrl = strl(
            &[
                strh(b"vids", *b"H264", 1, 5, 0, 0, 16, 16),
                video_strf(16, 16, b"H264", &[]),
            ]
            .concat(),
        );
        bad_idx.extend_from_slice(&hdrl(&avih(1, 16, 16, 0), &[vstrl]));
        bad_idx.extend_from_slice(&chunk(b"idx1", &[1, 2, 3]));
        assert_eq!(
            Movie::open(&riff(&bad_idx)).unwrap_err(),
            Error::Malformed("idx1 size is not a multiple of 16")
        );
        // Missing hdrl.
        let mut only_movi = Vec::new();
        only_movi.extend_from_slice(&list(b"movi", &chunk(b"00dc", b"x")));
        assert_eq!(
            Movie::open(&riff(&only_movi)).unwrap_err(),
            Error::Malformed("AVI has no hdrl list")
        );
    }

    #[test]
    fn unknown_chunk_types_and_bad_streams_are_reported() {
        let vstrl = strl(
            &[
                strh(b"vids", *b"H264", 1, 5, 1, 0, 16, 16),
                video_strf(16, 16, b"H264", &[]),
            ]
            .concat(),
        );
        let mut body = hdrl(&avih(1, 16, 16, 1), &[vstrl.clone()]);
        body.extend_from_slice(&list(b"movi", &chunk(b"00zz", b"x")));
        let avi = riff(&body);
        assert_eq!(
            Movie::open(&avi).unwrap_err(),
            Error::Malformed("movi chunk type does not match its stream kind")
        );
        let mut body2 = hdrl(&avih(1, 16, 16, 1), &[vstrl]);
        body2.extend_from_slice(&list(b"movi", &chunk(b"02dc", b"x")));
        let avi2 = riff(&body2);
        assert_eq!(
            Movie::open(&avi2).unwrap_err(),
            Error::Malformed("movi chunk references a stream without a header")
        );
    }

    #[test]
    fn palette_chunks_are_skipped_and_seek_helpers_work() {
        let vstrl = strl(
            &[
                strh(b"vids", *b"H264", 1, 10, 2, 0, 16, 16),
                video_strf(16, 16, b"H264", &[]),
            ]
            .concat(),
        );
        let movi = list(
            b"movi",
            &[
                chunk(b"00pc", &[0u8; 8]),
                chunk(b"00dc", b"one"),
                chunk(b"00dc", b"two"),
            ]
            .concat(),
        );
        let mut body = hdrl(&avih(1, 16, 16, 2), &[vstrl]);
        body.extend_from_slice(&movi);
        let avi = riff(&body);
        let movie = Movie::open(&avi).unwrap();
        assert_eq!(movie.samples.len(), 2);
        assert_eq!(movie.samples[0].pts_ns, 0);
        assert_eq!(movie.samples[1].pts_ns, 100_000_000);
        assert_eq!(movie.sample_at_or_after(0, 50_000_000), Some(1));
        assert_eq!(movie.sample_at_or_after(0, 100_000_000), Some(1));
        assert_eq!(movie.sample_at_or_after(0, 150_000_000), None);
        assert_eq!(movie.track_index(0), Some(0));
        assert_eq!(movie.track_index(1), None);
    }

    #[test]
    fn compressed_codec_mapping_is_case_insensitive() {
        assert_eq!(Codec::from_video_fourcc(*b"hvc1"), Codec::Hevc);
        assert_eq!(Codec::from_video_fourcc(*b"H265"), Codec::Hevc);
        assert_eq!(Codec::from_video_fourcc(*b"vp80"), Codec::Vp8);
        assert_eq!(Codec::from_video_fourcc(*b"VP90"), Codec::Vp9);
        assert_eq!(Codec::from_video_fourcc(*b"av01"), Codec::Av1);
        assert_eq!(Codec::from_video_fourcc(*b"MJPG"), Codec::Mjpeg);
        assert_eq!(Codec::from_video_fourcc([0; 4]), Codec::RawVideo);
        assert_eq!(
            Codec::from_video_fourcc(*b"XVID"),
            Codec::UnknownVideo(*b"XVID")
        );
        assert_eq!(Codec::from_audio_format(0x55), Codec::Mp3);
        assert_eq!(Codec::from_audio_format(0x50), Codec::MpegAudio);
        assert_eq!(Codec::from_audio_format(0x00FF), Codec::Aac);
        assert_eq!(
            Codec::from_audio_format(0x2000),
            Codec::UnknownAudio(0x2000)
        );
    }

    #[test]
    fn lists_nested_without_end_are_an_error() {
        let headers = list(b"hdrl", &avih(0, 0, 0, 0));
        let nested = |levels: usize| {
            let mut movi = Vec::new();
            for level in (0..levels).rev() {
                movi.extend_from_slice(b"LIST");
                put_u32(&mut movi, 4 + 12 * level as u32);
                movi.extend_from_slice(if level + 1 == levels { b"movi" } else { b"rec " });
            }
            riff(&[headers.clone(), movi].concat())
        };
        let deep = nested(500_000);
        assert_eq!(
            Movie::open(&deep).err(),
            Some(Error::Malformed("movi lists nested too deep"))
        );
        assert_ne!(
            Movie::open(&nested(3)).err(),
            Some(Error::Malformed("movi lists nested too deep"))
        );
    }

    /// Counts the bytes that are read.
    struct Counted<'a>(std::io::Cursor<&'a Vec<u8>>, usize);

    impl std::io::Read for Counted<'_> {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            let read = self.0.read(out)?;
            self.1 += read;
            Ok(read)
        }
    }

    impl std::io::Seek for Counted<'_> {
        fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
            self.0.seek(to)
        }
    }

    #[test]
    fn finds_sound_without_the_file_in_memory() {
        use std::io::Cursor;
        let header = avih(2, 16, 16, 1);
        let video = [strh(b"vids", *b"XVID", 1, 25, 1, 0, 16, 16), video_strf(16, 16, b"XVID", &[])];
        let audio = [
            strh(b"auds", [0; 4], 1, 32000, 9, 1, 0, 0),
            audio_strf(0x2000, 6, 48000, 0, 1, &[]),
            chunk(b"indx", &[0; 24]),
        ];
        let streams = [strl(&video.concat()), strl(&audio.concat())];
        let movi = [
            chunk(b"00dc", &[1; 5]),
            chunk(b"01wb", b"abc"),
            list(b"rec ", &chunk(b"01wb", b"defg")),
            chunk(b"ix01", &[0; 8]),
        ];
        let mut file = riff(&[hdrl(&header, &streams), list(b"movi", &movi.concat())].concat());
        let mut next = riff(&list(b"movi", &chunk(b"01wb", b"hi")));
        next[8..12].copy_from_slice(b"AVIX");
        file.extend(next);
        assert!(Movie::open(&file).is_err());
        let sound = find_sound(&mut Cursor::new(&file)).unwrap().unwrap();
        assert_eq!((sound.format_tag, sound.sample_rate, sound.channels), (0x2000, 48000, 6));
        let text = |sound: &Sound, file: &[u8]| {
            let parts = sound.places.iter();
            let bytes = parts.flat_map(|&(at, size)| file[at as usize..][..size as usize].to_vec());
            String::from_utf8(bytes.collect()).unwrap()
        };
        assert_eq!((text(&sound, &file).as_str(), sound.cut), ("abcdefghi", false));
        file.pop();
        let sound = find_sound(&mut Cursor::new(&file)).unwrap().unwrap();
        assert_eq!((text(&sound, &file).as_str(), sound.cut), ("abcdefgh", true));
        // Headers have to end with the list around them, and are read once.
        let silent = list(b"hdrl", &[chunk(b"avih", &[0; 56]), vec![0; 832]].concat());
        let small = list(b"rec ", &[silent.clone(), vec![0; 4]].concat());
        let mut many = riff(&list(b"movi", &small.repeat(500)));
        let mut counted = Counted(Cursor::new(&many), 0);
        // That of a file without sound.
        assert!(find_sound(&mut counted).unwrap().is_none());
        assert!(counted.1 < many.len() / 10, "{}", counted.1);
        // The first one now reaches over those that follow.
        let size = 12 + 12 + 12 + 4;
        assert_eq!(many[size - 4..][..8], *b"LIST\x84\x03\0\0");
        many[size..][..4].copy_from_slice(&100_000u32.to_le_bytes());
        let mut counted = Counted(Cursor::new(&many), 0);
        assert!(find_sound(&mut counted).is_err() && counted.1 < 1000);
        // No damage to the sizes makes it panic or read for ever.
        for at in 0..file.len() {
            let mut damaged = file.clone();
            damaged[at] = 0xff;
            let _ = find_sound(&mut Cursor::new(&damaged));
            let _ = find_sound(&mut Cursor::new(&file[..at]));
        }
        assert!(find_sound(&mut Cursor::new(b"RIFF")).unwrap().is_none());
    }
}
