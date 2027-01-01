//! MPEG-2 Transport Stream (ISO/IEC 13818-1) demuxer.
//!
//! Parses 188-byte transport packets, bare or with the 4-byte timestamps of
//! M2TS files, reconstructs the PAT and PMT tables,
//! follows adaptation fields (discontinuity, random access, PCR/OPCR,
//! splicing, private data and extension fields), and reassembles PES packets
//! into per-track samples carrying 33-bit PTS/DTS timestamps (converted to
//! nanoseconds) and a keyframe flag.
//!
//! The sample API mirrors `oc-mkv` and `oc-mp4`: [`Movie::open`] parses an
//! in-memory buffer, [`Movie::video_track`] / [`Movie::audio_track`] pick the
//! default tracks, and [`Movie::samples`] / [`Movie::sample_at_or_after`]
//! expose the elementary stream samples.  Unlike `oc-mkv`, a PES packet spans
//! several transport packets whose payloads are not contiguous in the input,
//! so samples own their payload bytes.
//!
//! The crate is written from ISO/IEC 13818-1 and is dependency free.

use std::fmt;

mod stream;

pub use stream::{find_tracks, ElementaryStream};

/// Size of a transport packet in the 188-byte format.
pub const PACKET_SIZE: usize = 188;
/// The MPEG-TS sync byte found at the start of every transport packet.
pub const SYNC_BYTE: u8 = 0x47;

/// Errors the demuxer can return.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Input does not look like an MPEG transport stream.
    NotTs,
    /// A transport stream sub-feature this demuxer does not implement.
    Unsupported(&'static str),
    /// A field ran past the end of its packet or buffer.
    Truncated(&'static str),
    /// A transport packet did not start with the sync byte.
    LostSync(usize),
    /// `transport_scrambling_control` was non-zero on a packet.
    Scrambled(u16),
    /// `PES_scrambling_control` was non-zero in a PES header.
    PesScrambled(u16),
    /// Continuity counter discontinuity without the adaptation indicator.
    Continuity { pid: u16, expected: u8, found: u8 },
    /// A malformed PSI section or PES header.
    Malformed(&'static str),
    /// No PAT/PMT described any program with a track.
    NoProgram,
    /// Reading the input file failed (`open_file` only).
    Io(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotTs => write!(f, "input is not an MPEG transport stream"),
            Error::Unsupported(what) => write!(f, "unsupported MPEG-TS feature: {what}"),
            Error::Truncated(what) => write!(f, "truncated {what}"),
            Error::LostSync(off) => write!(f, "lost MPEG-TS sync at offset {off}"),
            Error::Scrambled(pid) => {
                write!(f, "MPEG-TS transport is scrambled (PID 0x{pid:04x})")
            }
            Error::PesScrambled(pid) => {
                write!(f, "PES scrambling is not supported (PID 0x{pid:04x})")
            }
            Error::Continuity {
                pid,
                expected,
                found,
            } => write!(
                f,
                "continuity counter error on PID 0x{pid:04x}: expected {expected}, found {found}"
            ),
            Error::Malformed(what) => write!(f, "malformed MPEG-TS: {what}"),
            Error::NoProgram => write!(f, "transport stream has no PAT/PMT program"),
            Error::Io(e) => write!(f, "io error: {e}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// Packet framing found by the sync-byte sniffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PacketFormat {
    /// Standard 188-byte transport packets.
    Ts188,
    /// 192-byte packets: a 4-byte timestamp (M2TS / BDAV) before each packet.
    M2ts192,
    /// 204-byte packets: 188 payload bytes plus 16 Reed-Solomon parity bytes.
    Ts204,
}

/// Result of sniffing the sync-byte pattern of a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sniff {
    pub format: PacketFormat,
    /// Offset of the first transport packet (for M2TS this precedes the sync
    /// byte by the 4-byte timecode prefix).
    pub offset: usize,
}

fn sync_run(data: &[u8], start: usize, stride: usize) -> bool {
    if start + stride > data.len() || data[start] != SYNC_BYTE {
        return false;
    }
    let capacity = (data.len() - start) / stride;
    if capacity == 1 {
        // Exactly one packet: accept only when it fills the buffer.
        return data.len() - start == stride;
    }
    // Require up to three consecutive sync bytes at the packet stride.
    let need = capacity.min(3);
    for k in 1..need {
        if data[start + k * stride] != SYNC_BYTE {
            return false;
        }
    }
    true
}

/// Find the transport framing from the sync byte pattern (0x47 every 188,
/// 192 or 204 bytes).  Scans the first 8 KiB so leading padding is tolerated.
pub fn sniff(data: &[u8]) -> Option<Sniff> {
    let limit = data.len().min(8192);
    for start in 0..limit {
        if data[start] != SYNC_BYTE {
            continue;
        }
        if sync_run(data, start, 188) {
            return Some(Sniff {
                format: PacketFormat::Ts188,
                offset: start,
            });
        }
        if sync_run(data, start, 204) {
            return Some(Sniff {
                format: PacketFormat::Ts204,
                offset: start,
            });
        }
        if start >= 4 && sync_run(data, start, 192) {
            return Some(Sniff {
                format: PacketFormat::M2ts192,
                offset: start - 4,
            });
        }
    }
    None
}

/// True when `data` looks like an MPEG transport stream packet layout.
///
/// 188-byte and 192-byte (M2TS) packets are accepted by [`Movie::open`]; the
/// 204-byte (Reed-Solomon) packet layout is recognized here so callers can
/// hand it to the demuxer and get a named rejection instead of a generic
/// decode error.  Other containers whose leading bytes are an exact magic
/// (ISO BMFF, EBML, RIFF, IVF) are rejected before the sync-byte heuristic.
pub fn is_ts(data: &[u8]) -> bool {
    if data.len() >= 12 && &data[4..8] == b"ftyp" {
        return false;
    }
    if data.starts_with(&[0x1A, 0x45, 0xDF, 0xA3])
        || data.starts_with(b"RIFF")
        || data.starts_with(b"DKIF")
    {
        return false;
    }
    sniff(data).is_some()
}

/// Kind of an elementary stream announced in a PMT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackKind {
    Video,
    Audio,
    Other,
}

/// How a sample payload is framed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    Mpeg1Video,
    Mpeg2Video,
    Mpeg4Visual,
    Avc,
    Hevc,
    Vp9,
    Av1,
    Mpeg1Audio,
    Mpeg2Audio,
    AacAdts,
    AacLatm,
    Ac3,
    Eac3,
    Opus,
    /// DTS or DTS-HD, whichever it turns out to be.
    Dts,
    /// stream_type 0x06 without a codec-identifying registration descriptor.
    PrivateData,
    Unknown(u8),
}

/// Whether a stream of a type used for DTS is DTS, going by its registration.
fn is_dts(registration: [u8; 4]) -> bool {
    registration.starts_with(b"DTS") || &registration == b"HDMV"
}

impl Codec {
    /// Map a PMT `stream_type` and optional registration descriptor
    /// (ISO/IEC 13818-1 Table 2-34 and common private-data registrations).
    pub fn from_stream_type(stream_type: u8, registration: Option<[u8; 4]>) -> Codec {
        match stream_type {
            0x01 => return Codec::Mpeg1Video,
            0x02 => return Codec::Mpeg2Video,
            0x03 => return Codec::Mpeg1Audio,
            0x04 => return Codec::Mpeg2Audio,
            0x10 => return Codec::Mpeg4Visual,
            0x1B => return Codec::Avc,
            0x24 => return Codec::Hevc,
            0x0F => return Codec::AacAdts,
            0x11 => return Codec::AacLatm,
            0x81 => return Codec::Ac3,
            0x87 => return Codec::Eac3,
            // TS 102 114 annex F and the types of Blu-ray discs, which name
            // the formats core, High Resolution and Master Audio. SCTE-35
            // gives 0x86 another meaning, and says so with "CUEI".
            0x82 | 0x85 | 0x86 | 0x88 | 0x8A if registration.map_or(true, is_dts) => {
                return Codec::Dts
            }
            0x06 => {
                return match registration.as_ref() {
                    Some(r) if r == b"HEVC" => Codec::Hevc,
                    Some(r) if r == b"AVC1" || r == b"AVC3" => Codec::Avc,
                    Some(r) if r == b"AV01" => Codec::Av1,
                    Some(r) if r == b"VP09" => Codec::Vp9,
                    Some(r) if r == b"AC-3" => Codec::Ac3,
                    Some(r) if r == b"EAC3" => Codec::Eac3,
                    Some(r) if r == b"Opus" => Codec::Opus,
                    Some(r) if r.starts_with(b"DTS") => Codec::Dts,
                    _ => Codec::PrivateData,
                }
            }
            other => return Codec::Unknown(other),
        }
    }

    /// Video, audio or other category.
    pub fn kind(self) -> TrackKind {
        match self {
            Codec::Mpeg1Video
            | Codec::Mpeg2Video
            | Codec::Mpeg4Visual
            | Codec::Avc
            | Codec::Hevc
            | Codec::Vp9
            | Codec::Av1 => TrackKind::Video,
            Codec::Mpeg1Audio
            | Codec::Mpeg2Audio
            | Codec::AacAdts
            | Codec::AacLatm
            | Codec::Ac3
            | Codec::Eac3
            | Codec::Opus
            | Codec::Dts => TrackKind::Audio,
            Codec::PrivateData | Codec::Unknown(_) => TrackKind::Other,
        }
    }

    /// Stable short name, also used as the `oc-codecs` registry id for codecs
    /// the registry ships (`"hevc"`, `"avc"`, `"vp9"`, `"av1"`).
    pub fn name(self) -> &'static str {
        match self {
            Codec::Mpeg1Video => "mpeg1video",
            Codec::Mpeg2Video => "mpeg2video",
            Codec::Mpeg4Visual => "mpeg4visual",
            Codec::Avc => "avc",
            Codec::Hevc => "hevc",
            Codec::Vp9 => "vp9",
            Codec::Av1 => "av1",
            Codec::Mpeg1Audio => "mpeg1audio",
            Codec::Mpeg2Audio => "mpeg2audio",
            Codec::AacAdts => "aac",
            Codec::AacLatm => "aac_latm",
            Codec::Ac3 => "ac3",
            Codec::Eac3 => "eac3",
            Codec::Opus => "opus",
            Codec::Dts => "dts",
            Codec::PrivateData => "private_data",
            Codec::Unknown(_) => "unknown",
        }
    }

    /// Identifier in the `oc-codecs` video registry, when it has an adapter.
    pub fn registry_id(self) -> Option<&'static str> {
        match self {
            Codec::Avc => Some("avc"),
            Codec::Hevc => Some("hevc"),
            Codec::Vp9 => Some("vp9"),
            Codec::Av1 => Some("av1"),
            _ => None,
        }
    }
}

/// One elementary stream from a PMT.
#[derive(Clone, Debug)]
pub struct Track {
    /// Elementary PID carrying this stream's PES packets.
    pub pid: u16,
    /// Program number (PMT `program_number`).
    pub program_number: u16,
    /// PMT `stream_type`.
    pub stream_type: u8,
    /// `registration_descriptor` format identifier, when present.
    pub registration: Option<[u8; 4]>,
    /// Nominal kind from the stream type (or the sniffed private-data
    /// codec after the first sample).
    pub kind: TrackKind,
    /// Codec of the payload.
    pub codec: Codec,
    /// Raw ES-level descriptor bytes from the PMT.
    pub descriptors: Vec<u8>,
}

impl Track {
    pub fn is_video(&self) -> bool {
        self.kind == TrackKind::Video
    }
    pub fn is_audio(&self) -> bool {
        self.kind == TrackKind::Audio
    }
}

/// One program from the PAT / PMT.
#[derive(Clone, Debug)]
pub struct Program {
    pub number: u16,
    pub pmt_pid: u16,
    pub pcr_pid: u16,
    /// Raw program-level descriptor bytes from the PMT.
    pub descriptors: Vec<u8>,
}

/// One PCR observation from an adaptation field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pcr {
    pub pid: u16,
    /// Program clock reference in nanoseconds (27 MHz resolution).
    pub pcr_ns: i64,
    /// Byte offset of the transport packet in the input.
    pub offset: usize,
}

/// One demuxed PES payload.
#[derive(Clone, Debug)]
pub struct Sample {
    /// Index into `Movie::tracks`.
    pub track: usize,
    /// Elementary PID the PES arrived on.
    pub pid: u16,
    /// PES payload bytes (after the PES header).
    pub data: Vec<u8>,
    /// Presentation timestamp in nanoseconds, after 33-bit wrap unwrapping.
    pub pts_ns: Option<i64>,
    /// Decoding timestamp in nanoseconds, when carried separately.
    pub dts_ns: Option<i64>,
    pub keyframe: bool,
    /// The adaptation field random_access_indicator of the starting packet.
    pub random_access: bool,
    /// Ordinal of the transport packet that started this PES.
    pub start_packet: usize,
}

/// A parsed transport stream.
#[derive(Clone, Debug)]
pub struct Movie {
    pub programs: Vec<Program>,
    pub tracks: Vec<Track>,
    /// Samples in start-packet order across all tracks.
    pub samples: Vec<Sample>,
    /// PCR values in packet order.
    pub pcrs: Vec<Pcr>,
}

impl Movie {
    /// Parses an MPEG-TS buffer (PAT/PMT, adaptation fields, PCR and PES).
    pub fn open(data: &[u8]) -> Result<Movie> {
        let found = sniff(data).ok_or(Error::NotTs)?;
        // Every M2TS packet has four bytes of its own before the usual 188.
        let (stride, prefix) = match found.format {
            PacketFormat::Ts188 => (PACKET_SIZE, 0),
            PacketFormat::M2ts192 => (PACKET_SIZE + 4, 4),
            PacketFormat::Ts204 => {
                return Err(Error::Unsupported("204-byte packets (Reed-Solomon parity)"))
            }
        };
        let start = found.offset;
        let body = &data[start..];
        if body.is_empty() {
            return Err(Error::NotTs);
        }
        if body.len() % stride != 0 {
            return Err(Error::Truncated("transport packet"));
        }
        let packets = Packets {
            body,
            stride,
            prefix,
            base_offset: start,
        };

        let mut movie = Movie {
            programs: Vec::new(),
            tracks: Vec::new(),
            samples: Vec::new(),
            pcrs: Vec::new(),
        };
        parse_tables(&packets, &mut movie)?;
        if movie.tracks.is_empty() {
            return Err(Error::NoProgram);
        }
        parse_elementary(&packets, &mut movie)?;
        movie.samples.sort_by_key(|s| s.start_packet);
        Ok(movie)
    }

    /// First video track, if any.
    pub fn video_track(&self) -> Option<&Track> {
        self.tracks.iter().find(|t| t.kind == TrackKind::Video)
    }

    /// First audio track, if any.
    pub fn audio_track(&self) -> Option<&Track> {
        self.tracks.iter().find(|t| t.kind == TrackKind::Audio)
    }

    /// Track index (into `tracks`) by elementary PID.
    pub fn track_index(&self, pid: u16) -> Option<usize> {
        self.tracks.iter().position(|t| t.pid == pid)
    }

    /// First sample of `track` at or after `pts_ns`, preferring the smallest
    /// presentation timestamp (earliest in file order on ties).
    pub fn sample_at_or_after(&self, track: usize, pts_ns: i64) -> Option<usize> {
        let mut best: Option<(i64, usize)> = None;
        for (i, s) in self.samples.iter().enumerate() {
            if s.track != track {
                continue;
            }
            if let Some(pts) = s.pts_ns {
                if pts < pts_ns {
                    continue;
                }
                if best.map_or(true, |(b, bi)| (pts, i) < (b, bi)) {
                    best = Some((pts, i));
                }
            }
        }
        best.map(|(_, i)| i)
    }

    /// PES payloads for a track, in file order.
    pub fn track_samples(&self, track: usize) -> impl Iterator<Item = &Sample> {
        self.samples.iter().filter(move |s| s.track == track)
    }
}

/// Owned-input counterpart of [`Movie::open`], mirroring `oc_mkv::OwnedMovie`
/// and `oc_mp4::open`.  `Movie` already owns its sample payloads, so this is
/// a thin wrapper with accessors bound to `&self`.
#[derive(Clone, Debug)]
pub struct OwnedMovie {
    movie: Movie,
}

impl OwnedMovie {
    /// Reads `path` and parses it as an MPEG transport stream.
    pub fn open_file(path: &str) -> Result<OwnedMovie> {
        let data = std::fs::read(path).map_err(|e| Error::Io(e.to_string()))?;
        Self::open(data)
    }

    /// Parses an owned buffer.
    pub fn open(data: Vec<u8>) -> Result<OwnedMovie> {
        Ok(OwnedMovie {
            movie: Movie::open(&data)?,
        })
    }

    pub fn movie(&self) -> &Movie {
        &self.movie
    }
}

impl std::ops::Deref for OwnedMovie {
    type Target = Movie;
    fn deref(&self) -> &Movie {
        &self.movie
    }
}

impl OwnedMovie {
    pub fn tracks(&self) -> &[Track] {
        &self.movie.tracks
    }
    pub fn samples(&self) -> &[Sample] {
        &self.movie.samples
    }
    pub fn pcrs(&self) -> &[Pcr] {
        &self.movie.pcrs
    }
    pub fn programs(&self) -> &[Program] {
        &self.movie.programs
    }
    pub fn video_track(&self) -> Option<&Track> {
        self.movie.video_track()
    }
    pub fn audio_track(&self) -> Option<&Track> {
        self.movie.audio_track()
    }
    pub fn track_index(&self, pid: u16) -> Option<usize> {
        self.movie.track_index(pid)
    }
    pub fn sample_at_or_after(&self, track: usize, pts_ns: i64) -> Option<usize> {
        self.movie.sample_at_or_after(track, pts_ns)
    }
}

// ---------------------------------------------------------------------------
// Transport packet and PSI parsing
// ---------------------------------------------------------------------------

/// The transport packets of a file, without what a layout puts between them.
struct Packets<'a> {
    body: &'a [u8],
    stride: usize,
    prefix: usize,
    /// Of `body` in the file.
    base_offset: usize,
}

impl<'a> Packets<'a> {
    /// Each packet with its offset in the file.
    fn iter(&self) -> impl Iterator<Item = (usize, &'a [u8])> + 'a {
        let (stride, prefix) = (self.stride, self.prefix);
        let first = self.base_offset + prefix;
        self.body
            .chunks_exact(stride)
            .enumerate()
            .map(move |(k, chunk)| (first + k * stride, &chunk[prefix..prefix + PACKET_SIZE]))
    }
}

struct PacketView<'a> {
    pid: u16,
    pusi: bool,
    cc: u8,
    payload: &'a [u8],
    discontinuity: bool,
    random_access: bool,
    pcr: Option<(u64, u16)>, // (base at 90 kHz, extension at 27 MHz)
}

fn parse_packet<'a>(pkt: &'a [u8], offset: usize) -> Result<PacketView<'a>> {
    debug_assert_eq!(pkt.len(), PACKET_SIZE);
    if pkt[0] != SYNC_BYTE {
        return Err(Error::LostSync(offset));
    }
    // transport_error_indicator: the packet payload is known to be corrupt.
    if pkt[1] & 0x80 != 0 {
        return Err(Error::Malformed("transport_error_indicator set"));
    }
    let pusi = pkt[1] & 0x40 != 0;
    let pid = (((pkt[1] & 0x1F) as u16) << 8) | pkt[2] as u16;
    if pid == 0x1FFF {
        return Ok(PacketView {
            pid,
            pusi,
            cc: pkt[3] & 0x0F,
            payload: &[],
            discontinuity: false,
            random_access: false,
            pcr: None,
        });
    }
    if (pkt[3] >> 6) & 0x03 != 0 {
        return Err(Error::Scrambled(pid));
    }
    let afc = (pkt[3] >> 4) & 0x03;
    let cc = pkt[3] & 0x0F;
    let mut discontinuity = false;
    let mut random_access = false;
    let mut pcr = None;
    let mut payload_start = 4;
    if afc == 0 {
        return Err(Error::Malformed("adaptation_field_control 00"));
    }
    if afc & 0x02 != 0 {
        if 5 > pkt.len() {
            return Err(Error::Truncated("adaptation field"));
        }
        let af_len = pkt[4] as usize;
        if af_len > 183 {
            return Err(Error::Malformed("adaptation_field_length"));
        }
        let af = &pkt[5..5 + af_len];
        payload_start = 5 + af_len;
        if af_len > 0 {
            let flags = af[0];
            discontinuity = flags & 0x80 != 0;
            random_access = flags & 0x40 != 0;
            let mut pos = 1usize;
            if flags & 0x10 != 0 {
                // PCR: 33-bit base, 6 reserved bits, 9-bit extension.
                if pos + 6 > af.len() {
                    return Err(Error::Truncated("PCR field"));
                }
                let b = &af[pos..pos + 6];
                let base = ((b[0] as u64) << 25)
                    | ((b[1] as u64) << 17)
                    | ((b[2] as u64) << 9)
                    | ((b[3] as u64) << 1)
                    | ((b[4] as u64) >> 7);
                let ext = (((b[4] & 0x01) as u16) << 8) | b[5] as u16;
                pcr = Some((base & 0x1_FFFF_FFFF, ext));
                pos += 6;
            }
            if flags & 0x08 != 0 {
                if pos + 6 > af.len() {
                    return Err(Error::Truncated("OPCR field"));
                }
                pos += 6;
            }
            if flags & 0x04 != 0 {
                if pos + 1 > af.len() {
                    return Err(Error::Truncated("splice_countdown"));
                }
                pos += 1;
            }
            if flags & 0x02 != 0 {
                if pos + 1 > af.len() {
                    return Err(Error::Truncated("transport_private_data_length"));
                }
                let len = af[pos] as usize;
                pos += 1;
                if pos + len > af.len() {
                    return Err(Error::Truncated("transport_private_data"));
                }
                pos += len;
            }
            if flags & 0x01 != 0 {
                if pos + 1 > af.len() {
                    return Err(Error::Truncated("adaptation_field_extension_length"));
                }
                let len = af[pos] as usize;
                pos += 1;
                if pos + len > af.len() {
                    return Err(Error::Truncated("adaptation_field_extension"));
                }
            }
        }
    }
    if afc & 0x01 == 0 {
        payload_start = pkt.len();
    }
    if payload_start > pkt.len() {
        return Err(Error::Truncated("transport packet payload"));
    }
    Ok(PacketView {
        pid,
        pusi,
        cc,
        payload: &pkt[payload_start..],
        discontinuity,
        random_access,
        pcr,
    })
}

/// Reassembles PSI sections from a single PID, honoring pointer_field.
struct SectionAssembler {
    buf: Vec<u8>,
    active: bool,
}

impl SectionAssembler {
    fn new() -> SectionAssembler {
        SectionAssembler {
            buf: Vec::new(),
            active: false,
        }
    }

    fn clear(&mut self) {
        self.buf.clear();
        self.active = false;
    }

    fn feed(&mut self, payload: &[u8], pusi: bool) -> Result<Vec<Vec<u8>>> {
        let mut out = Vec::new();
        if pusi {
            if payload.is_empty() {
                self.clear();
                return Ok(out);
            }
            let pointer = payload[0] as usize;
            if 1 + pointer > payload.len() {
                self.clear();
                return Err(Error::Malformed("PSI pointer_field past payload"));
            }
            if self.active && pointer > 0 {
                self.buf.extend_from_slice(&payload[1..1 + pointer]);
                self.extract(&mut out);
            }
            // Whatever remains belongs to the new section starting at
            // 1 + pointer; a partial old section is dropped.
            self.buf.clear();
            self.active = false;
            let rest = &payload[1 + pointer..];
            if !rest.is_empty() {
                self.buf.extend_from_slice(rest);
                self.active = true;
                self.extract(&mut out);
            }
        } else if self.active {
            self.buf.extend_from_slice(payload);
            self.extract(&mut out);
        }
        Ok(out)
    }

    fn extract(&mut self, out: &mut Vec<Vec<u8>>) {
        loop {
            if self.buf.is_empty() {
                self.active = false;
                return;
            }
            if self.buf.len() < 3 {
                return;
            }
            if self.buf[0] == 0xFF {
                // Stuffing byte: no more sections in this payload.
                self.clear();
                return;
            }
            let syntax = self.buf[1] & 0x80 != 0;
            let section_len = (((self.buf[1] & 0x0F) as usize) << 8) | self.buf[2] as usize;
            if !syntax || section_len < 5 || section_len > 1021 {
                self.clear();
                return;
            }
            let total = 3 + section_len;
            if self.buf.len() < total {
                return;
            }
            let section: Vec<u8> = self.buf.drain(..total).collect();
            out.push(section);
        }
    }
}

/// CRC-32/MPEG-2 as used for PSI sections (poly 0x04C11DB7, MSB first,
/// initial value 0xFFFFFFFF, no final inversion).
fn crc32_mpeg2(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in data {
        crc ^= (byte as u32) << 24;
        for _ in 0..8 {
            if crc & 0x8000_0000 != 0 {
                crc = (crc << 1) ^ 0x04C1_1DB7;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

fn section_crc_ok(section: &[u8]) -> bool {
    if section.len() < 4 {
        return false;
    }
    let body = &section[..section.len() - 4];
    let stored = u32::from_be_bytes([
        section[section.len() - 4],
        section[section.len() - 3],
        section[section.len() - 2],
        section[section.len() - 1],
    ]);
    crc32_mpeg2(body) == stored
}

/// What DVB says private data is, with the descriptors for AC-3, enhanced AC-3 and DTS
/// (ETSI EN 300 468, Table 12).
fn codec_of_descriptors(mut descriptors: &[u8]) -> Option<Codec> {
    while let [tag, length, rest @ ..] = descriptors {
        match tag {
            0x6a => return Some(Codec::Ac3),
            0x7a => return Some(Codec::Eac3),
            0x7b => return Some(Codec::Dts),
            _ => descriptors = rest.get(usize::from(*length)..).unwrap_or_default(),
        }
    }
    None
}

fn parse_registration(descriptors: &[u8]) -> Option<[u8; 4]> {
    let mut i = 0usize;
    while i + 2 <= descriptors.len() {
        let tag = descriptors[i];
        let len = descriptors[i + 1] as usize;
        i += 2;
        if i + len > descriptors.len() {
            return None;
        }
        if tag == 0x05 && len >= 4 {
            return Some([
                descriptors[i],
                descriptors[i + 1],
                descriptors[i + 2],
                descriptors[i + 3],
            ]);
        }
        i += len;
    }
    None
}

fn parse_pat_section(section: &[u8], movie: &mut Movie) -> Result<()> {
    if section.len() < 12 || section[0] != 0x00 {
        return Ok(());
    }
    if section[1] & 0xC0 != 0x80 {
        return Ok(());
    }
    if !section_crc_ok(section) {
        // A bad-CRC section is discarded, as ISO/IEC 13818-1 recommends.
        return Ok(());
    }
    let current_next = section[5] & 0x01 != 0;
    if !current_next {
        return Ok(());
    }
    let end = section.len() - 4;
    let mut pos = 8usize;
    while pos + 4 <= end {
        let number = u16::from_be_bytes([section[pos], section[pos + 1]]);
        let pid = (((section[pos + 2] & 0x1F) as u16) << 8) | section[pos + 3] as u16;
        pos += 4;
        if number == 0 {
            // program_number 0 carries the network PID (NIT).
            continue;
        }
        if let Some(program) = movie.programs.iter_mut().find(|p| p.number == number) {
            program.pmt_pid = pid;
        } else {
            movie.programs.push(Program {
                number,
                pmt_pid: pid,
                pcr_pid: 0,
                descriptors: Vec::new(),
            });
        }
    }
    Ok(())
}

fn parse_pmt_section(section: &[u8], pmt_pid: u16, movie: &mut Movie) -> Result<()> {
    if section.len() < 16 || section[0] != 0x02 {
        return Ok(());
    }
    if section[1] & 0xC0 != 0x80 {
        return Ok(());
    }
    if !section_crc_ok(section) {
        return Ok(());
    }
    if section[5] & 0x01 == 0 {
        return Ok(());
    }
    let program_number = u16::from_be_bytes([section[3], section[4]]);
    let pcr_pid = (((section[8] & 0x1F) as u16) << 8) | section[9] as u16;
    let program_info_length = (((section[10] & 0x0F) as usize) << 8) | section[11] as usize;
    let end = section.len() - 4;
    if 12 + program_info_length > end {
        return Err(Error::Malformed("PMT program_info_length"));
    }
    let program_descriptors = section[12..12 + program_info_length].to_vec();
    let program = match movie
        .programs
        .iter_mut()
        .find(|p| p.number == program_number)
    {
        Some(program) => program,
        None => {
            // A PMT for a program the PAT did not announce is ignored.
            return Ok(());
        }
    };
    if program.pmt_pid != pmt_pid {
        return Ok(());
    }
    let registered = parse_registration(&program_descriptors);
    let cues = registered.as_ref() == Some(b"CUEI");
    let is_blu_ray = registered.as_ref() == Some(b"HDMV");
    program.pcr_pid = pcr_pid;
    program.descriptors = program_descriptors;

    let mut pos = 12 + program_info_length;
    while pos + 5 <= end {
        let stream_type = section[pos];
        let pid = (((section[pos + 1] & 0x1F) as u16) << 8) | section[pos + 2] as u16;
        let es_info_length =
            (((section[pos + 3] & 0x0F) as usize) << 8) | section[pos + 4] as usize;
        pos += 5;
        if pos + es_info_length > end {
            return Err(Error::Malformed("PMT ES_info_length"));
        }
        let descriptors = section[pos..pos + es_info_length].to_vec();
        pos += es_info_length;
        let registration = parse_registration(&descriptors);
        let codec = match Codec::from_stream_type(stream_type, registration) {
            // SCTE-35 registers the whole program.
            Codec::Dts if registration.is_none() && cues => Codec::Unknown(stream_type),
            Codec::PrivateData => codec_of_descriptors(&descriptors).unwrap_or(Codec::PrivateData),
            // Blu-ray discs: E-AC-3, and that of the second sound.
            Codec::Unknown(0x84 | 0xa1) if is_blu_ray => Codec::Eac3,
            codec => codec,
        };
        if let Some(track) = movie.tracks.iter_mut().find(|t| t.pid == pid) {
            track.program_number = program_number;
            track.stream_type = stream_type;
            track.registration = registration;
            track.kind = codec.kind();
            track.codec = codec;
            track.descriptors = descriptors;
        } else {
            movie.tracks.push(Track {
                pid,
                program_number,
                stream_type,
                registration,
                kind: codec.kind(),
                codec,
                descriptors,
            });
        }
    }
    Ok(())
}

fn parse_tables(packets: &Packets, movie: &mut Movie) -> Result<()> {
    // The PAT is collected over the whole file first, so a PMT that appears
    // before its PAT in the stream still resolves.
    let mut pat = SectionAssembler::new();
    for (offset, pkt) in packets.iter() {
        let view = match parse_packet(pkt, offset) {
            Ok(v) => v,
            Err(Error::Malformed("transport_error_indicator set")) => continue,
            // Scrambling is reported with its PID once elementary packets are
            // walked; the table scan skips those packets.
            Err(Error::Scrambled(_)) => continue,
            Err(e) => return Err(e),
        };
        if view.pid != 0x0000 {
            continue;
        }
        for section in pat.feed(view.payload, view.pusi)? {
            parse_pat_section(&section, movie)?;
        }
    }

    let mut pmts: Vec<(u16, SectionAssembler)> = Vec::new();
    for (offset, pkt) in packets.iter() {
        let view = match parse_packet(pkt, offset) {
            Ok(v) => v,
            Err(Error::Malformed("transport_error_indicator set")) => continue,
            Err(Error::Scrambled(_)) => continue,
            Err(e) => return Err(e),
        };
        if view.pid == 0x1FFF || view.pid == 0x0000 {
            continue;
        }
        if !movie.programs.iter().any(|p| p.pmt_pid == view.pid) {
            continue;
        }
        if !pmts.iter().any(|(pid, _)| *pid == view.pid) {
            pmts.push((view.pid, SectionAssembler::new()));
        }
        let assembler = &mut pmts.iter_mut().find(|(pid, _)| *pid == view.pid).unwrap().1;
        for section in assembler.feed(view.payload, view.pusi)? {
            parse_pmt_section(&section, view.pid, movie)?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// PES reassembly
// ---------------------------------------------------------------------------

fn pes_stream_id_has_optional_header(stream_id: u8) -> bool {
    !matches!(
        stream_id,
        0xBC | 0xBE | 0xBF | 0xF0 | 0xF1 | 0xF2 | 0xF8 | 0xFF
    )
}

fn parse_pes_timestamp(bytes: &[u8], expected_prefix: u8) -> Result<u64> {
    if bytes.len() < 5 {
        return Err(Error::Truncated("PES timestamp"));
    }
    let b = &bytes[..5];
    if (b[0] >> 4) != expected_prefix || b[0] & 1 != 1 || b[2] & 1 != 1 || b[4] & 1 != 1 {
        return Err(Error::Malformed("PES timestamp marker bits"));
    }
    Ok(((((b[0] >> 1) & 0x07) as u64) << 30)
        | ((b[1] as u64) << 22)
        | ((((b[2] >> 1) & 0x7F) as u64) << 15)
        | ((b[3] as u64) << 7)
        | (((b[4] >> 1) & 0x7F) as u64))
}

fn ticks_to_ns(ticks: i64) -> i64 {
    // 90 kHz clock: 1 tick = 1/90000 s = 100000/9 ns ≈ 11111.111 ns.
    ticks.saturating_mul(100_000) / 9
}

fn unwrap_clock(prev: &mut Option<i64>, raw: i64, modulus: i64) -> i64 {
    let raw = raw.rem_euclid(modulus);
    match *prev {
        None => {
            *prev = Some(raw);
            raw
        }
        Some(p) => {
            let half = modulus / 2;
            let mut delta = raw - p.rem_euclid(modulus);
            if delta >= half {
                delta -= modulus;
            } else if delta < -half {
                delta += modulus;
            }
            let value = p + delta;
            *prev = Some(value);
            value
        }
    }
}

struct PesAccumulator {
    buf: Vec<u8>,
    active: bool,
    /// Total raw PES bytes (header included) when PES_packet_length != 0.
    expected_total: Option<usize>,
    random_access: bool,
    start_packet: usize,
}

impl PesAccumulator {
    fn new() -> PesAccumulator {
        PesAccumulator {
            buf: Vec::new(),
            active: false,
            expected_total: None,
            random_access: false,
            start_packet: 0,
        }
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.active = false;
        self.expected_total = None;
    }

    /// Append bytes, learning the bound from the PES_packet_length field once
    /// the first six bytes have arrived.  Returns true when a bounded PES is
    /// complete.
    fn append(&mut self, mut data: &[u8]) -> bool {
        if !self.active {
            return false;
        }
        if self.expected_total.is_none() && self.buf.len() < 6 {
            let take = (6 - self.buf.len()).min(data.len());
            self.buf.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.buf.len() == 6 {
                let len = u16::from_be_bytes([self.buf[4], self.buf[5]]) as usize;
                if len != 0 {
                    self.expected_total = Some(6 + len);
                }
            }
        }
        if !data.is_empty() {
            let take = match self.expected_total {
                Some(total) => total.saturating_sub(self.buf.len()).min(data.len()),
                None => data.len(),
            };
            self.buf.extend_from_slice(&data[..take]);
        }
        match self.expected_total {
            Some(total) => self.buf.len() >= total,
            None => false,
        }
    }

    fn is_complete(&self) -> bool {
        match self.expected_total {
            Some(total) => self.buf.len() >= total,
            None => false,
        }
    }

    /// Takes the accumulated PES bytes together with the starting packet's
    /// random-access flag and packet ordinal, then clears the accumulator.
    fn finish(&mut self) -> (Vec<u8>, bool, usize) {
        let raw = std::mem::take(&mut self.buf);
        let random_access = self.random_access;
        let start_packet = self.start_packet;
        self.reset();
        (raw, random_access, start_packet)
    }
}

struct TrackState {
    accumulator: PesAccumulator,
    last_cc: Option<u8>,
    pending_discontinuity: bool,
    last_pts: Option<i64>,
    last_dts: Option<i64>,
}

fn finalize_pes(
    raw: Vec<u8>,
    movie: &mut Movie,
    track_index: usize,
    pid: u16,
    random_access: bool,
    start_packet: usize,
    state: &mut TrackState,
) -> Result<()> {
    if raw.len() < 6 {
        return Err(Error::Truncated("PES header"));
    }
    if raw[0] != 0x00 || raw[1] != 0x00 || raw[2] != 0x01 {
        return Err(Error::Malformed("PES start code prefix"));
    }
    let stream_id = raw[3];
    if !pes_stream_id_has_optional_header(stream_id) {
        // Padding, private_stream_2 and similar packets carry no PES header
        // we map to a sample.
        return Ok(());
    }
    if raw.len() < 9 {
        return Err(Error::Truncated("PES header"));
    }
    if raw[6] & 0xC0 != 0x80 {
        return Err(Error::Malformed("PES marker bits"));
    }
    if (raw[6] >> 4) & 0x03 != 0 {
        return Err(Error::PesScrambled(pid));
    }
    let flags = raw[7];
    let pts_dts = (flags >> 6) & 0x03;
    let header_data_length = raw[8] as usize;
    let pes_packet_length = u16::from_be_bytes([raw[4], raw[5]]) as usize;
    let packet_end = if pes_packet_length == 0 {
        raw.len()
    } else {
        (6 + pes_packet_length).min(raw.len())
    };
    if pes_packet_length != 0 && raw.len() < 6 + pes_packet_length {
        return Err(Error::Truncated("PES packet payload"));
    }
    let payload_start = 9 + header_data_length;
    if payload_start > raw.len() || payload_start > packet_end {
        return Err(Error::Malformed("PES header_data_length"));
    }

    let (pts_raw, dts_raw) = match pts_dts {
        0 => (None, None),
        1 => return Err(Error::Malformed("PES PTS_DTS_flags 01 is forbidden")),
        2 => {
            if header_data_length < 5 {
                return Err(Error::Malformed("PES PTS header length"));
            }
            let pts = parse_pes_timestamp(&raw[9..], 0b0010)?;
            (Some(pts), None)
        }
        3 => {
            if header_data_length < 10 {
                return Err(Error::Malformed("PES PTS/DTS header length"));
            }
            let pts = parse_pes_timestamp(&raw[9..], 0b0011)?;
            let dts = parse_pes_timestamp(&raw[14..], 0b0001)?;
            (Some(pts), Some(dts))
        }
        _ => unreachable!(),
    };
    let pts_ns = pts_raw.map(|raw| {
        let unwrapped = unwrap_clock(&mut state.last_pts, raw as i64, 1 << 33);
        ticks_to_ns(unwrapped)
    });
    let dts_ns = dts_raw.map(|raw| {
        let unwrapped = unwrap_clock(&mut state.last_dts, raw as i64, 1 << 33);
        ticks_to_ns(unwrapped)
    });

    let payload = raw[payload_start..packet_end].to_vec();
    if payload.is_empty() {
        return Ok(());
    }

    // Private-data streams (stream_type 0x06) with no registration
    // descriptor are classified from the first usable payload.
    {
        let track = &mut movie.tracks[track_index];
        if track.codec == Codec::PrivateData {
            if let Some(codec) = classify_private(&payload) {
                track.codec = codec;
                track.kind = codec.kind();
            }
        }
    }
    let codec = movie.tracks[track_index].codec;
    let keyframe = match codec {
        Codec::Hevc => hevc_keyframe(&payload),
        Codec::Avc => avc_keyframe(&payload),
        Codec::Vp9 => vp9_keyframe(&payload),
        Codec::Av1 => av1_keyframe(&payload),
        Codec::Mpeg1Video | Codec::Mpeg2Video => mpeg_video_keyframe(&payload),
        Codec::Mpeg1Audio
        | Codec::Mpeg2Audio
        | Codec::AacAdts
        | Codec::AacLatm
        | Codec::Ac3
        | Codec::Eac3
        | Codec::Dts => true,
        _ => random_access,
    };
    movie.samples.push(Sample {
        track: track_index,
        pid,
        data: payload,
        pts_ns,
        dts_ns,
        keyframe,
        random_access,
        start_packet,
    });
    Ok(())
}

fn parse_elementary(packets: &Packets, movie: &mut Movie) -> Result<()> {
    let mut pid_to_track: Vec<Option<usize>> = vec![None; 8192];
    for (i, track) in movie.tracks.iter().enumerate() {
        pid_to_track[track.pid as usize] = Some(i);
    }
    let mut states: Vec<TrackState> = movie
        .tracks
        .iter()
        .map(|_| TrackState {
            accumulator: PesAccumulator::new(),
            last_cc: None,
            pending_discontinuity: false,
            last_pts: None,
            last_dts: None,
        })
        .collect();
    let mut pcr_prev: Vec<Option<i64>> = vec![None; 8192];

    for (pkt_index, (offset, pkt)) in packets.iter().enumerate() {
        let view = match parse_packet(pkt, offset) {
            Ok(view) => view,
            Err(Error::Malformed("transport_error_indicator set")) => continue,
            Err(e) => return Err(e),
        };
        if view.pid == 0x1FFF {
            continue;
        }
        if let Some((base, ext)) = view.pcr {
            let raw_ticks = (base as i64) * 300 + ext as i64;
            let modulus = (1i64 << 33) * 300;
            let unwrapped = unwrap_clock(&mut pcr_prev[view.pid as usize], raw_ticks, modulus);
            movie.pcrs.push(Pcr {
                pid: view.pid,
                // 27 MHz ticks: 1 tick = 1/27_000_000 s; ns = ticks * 1000 / 27.
                pcr_ns: unwrapped.saturating_mul(1000) / 27,
                offset,
            });
        }
        let track_index = match pid_to_track.get(view.pid as usize).copied().flatten() {
            Some(t) => t,
            None => continue,
        };
        // The discontinuity indicator can sit on an adaptation-only packet
        // (2.4.3.5), so remember it until the next packet with payload.
        let state = &mut states[track_index];
        if view.discontinuity {
            state.pending_discontinuity = true;
        }
        // Continuity counter applies to packets carrying payload (afc & 1).
        let has_payload = ((pkt[3] >> 4) & 0x01) != 0;
        if has_payload {
            if let Some(last) = state.last_cc {
                if !view.discontinuity && !state.pending_discontinuity {
                    if view.cc == last {
                        // Duplicate transport packet: ignore its payload.
                        continue;
                    }
                    let expected = last.wrapping_add(1) & 0x0F;
                    if view.cc != expected {
                        return Err(Error::Continuity {
                            pid: view.pid,
                            expected,
                            found: view.cc,
                        });
                    }
                }
            }
            state.pending_discontinuity = false;
            state.last_cc = Some(view.cc);
        }
        if view.pusi {
            let state = &mut states[track_index];
            if state.accumulator.active {
                if state.accumulator.is_complete() || state.accumulator.expected_total.is_none() {
                    let (raw, random_access, start_packet) = state.accumulator.finish();
                    finalize_pes(
                        raw,
                        movie,
                        track_index,
                        view.pid,
                        random_access,
                        start_packet,
                        state,
                    )?;
                } else {
                    return Err(Error::Truncated("PES packet"));
                }
            }
            if view.payload.len() < 3 || &view.payload[..3] != [0, 0, 1] {
                return Err(Error::Malformed("PES start code prefix"));
            }
            state.accumulator.reset();
            state.accumulator.active = true;
            state.accumulator.random_access = view.random_access;
            state.accumulator.start_packet = pkt_index;
            let complete = state.accumulator.append(view.payload);
            if complete {
                let (raw, random_access, start_packet) = state.accumulator.finish();
                finalize_pes(
                    raw,
                    movie,
                    track_index,
                    view.pid,
                    random_access,
                    start_packet,
                    state,
                )?;
            }
        } else {
            let state = &mut states[track_index];
            if state.accumulator.active {
                let complete = state.accumulator.append(view.payload);
                if complete {
                    let (raw, random_access, start_packet) = state.accumulator.finish();
                    finalize_pes(
                        raw,
                        movie,
                        track_index,
                        view.pid,
                        random_access,
                        start_packet,
                        state,
                    )?;
                }
            }
        }
    }

    // Flush PES packets still open at end of stream.  Samples are re-sorted
    // by their starting packet afterwards, so the order here does not matter.
    let mut pending: Vec<usize> = Vec::new();
    for (i, state) in states.iter().enumerate() {
        if state.accumulator.active {
            if let Some(expected) = state.accumulator.expected_total {
                if state.accumulator.buf.len() < expected {
                    return Err(Error::Truncated("PES packet"));
                }
            }
            pending.push(i);
        }
    }
    for track_index in pending {
        let pid = movie.tracks[track_index].pid;
        let state = &mut states[track_index];
        let (raw, random_access, start_packet) = state.accumulator.finish();
        finalize_pes(
            raw,
            movie,
            track_index,
            pid,
            random_access,
            start_packet,
            state,
        )?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Codec classification and keyframe detection
// ---------------------------------------------------------------------------

fn next_start_code(data: &[u8], mut pos: usize) -> Option<(usize, usize)> {
    while pos + 3 <= data.len() {
        if data[pos] == 0 && data[pos + 1] == 0 {
            if data[pos + 2] == 1 {
                return Some((pos, 3));
            }
            if data[pos + 2] == 0 && pos + 3 < data.len() && data[pos + 3] == 1 {
                return Some((pos, 4));
            }
        }
        pos += 1;
    }
    None
}

fn annex_b_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut nals = Vec::new();
    let mut pos = 0usize;
    while let Some((start, code_len)) = next_start_code(data, pos) {
        let content = start + code_len;
        if content > data.len() {
            break;
        }
        let end = next_start_code(data, content)
            .map(|(next, _)| next)
            .unwrap_or(data.len());
        if end > content {
            nals.push(&data[content..end]);
        }
        pos = content.max(start + 1);
        if end >= data.len() {
            break;
        }
    }
    nals
}

fn hevc_keyframe(data: &[u8]) -> bool {
    for nal in annex_b_nals(data) {
        if nal.len() < 2 {
            continue;
        }
        let nal_type = (nal[0] >> 1) & 0x3F;
        if nal_type < 32 {
            // IRAP pictures: BLA_W_LP .. CRA_NUT (16..=21).
            return matches!(nal_type, 16..=21);
        }
    }
    false
}

fn avc_keyframe(data: &[u8]) -> bool {
    for nal in annex_b_nals(data) {
        if !nal.is_empty() && nal[0] & 0x1F == 5 {
            return true;
        }
    }
    false
}

fn vp9_keyframe(data: &[u8]) -> bool {
    if data.is_empty() {
        return false;
    }
    let b = data[0];
    // Uncompressed header bits, MSB first: frame_marker(2)=10, profile_low(1),
    // profile_high(1), show_existing_frame(1), frame_type(1), show_frame(1),
    // error_resilient_mode(1).  A keyframe has show_existing=0 and type 0.
    if b >> 6 != 0b10 {
        return false;
    }
    let show_existing = b & 0x08 != 0;
    let frame_type = (b >> 2) & 1;
    !show_existing && frame_type == 0
}

fn read_leb128(data: &[u8], pos: &mut usize) -> Option<usize> {
    let mut value = 0usize;
    let mut shift = 0u32;
    loop {
        let byte = *data.get(*pos)?;
        *pos += 1;
        value |= ((byte & 0x7F) as usize).checked_shl(shift)?;
        if byte & 0x80 == 0 {
            return Some(value);
        }
        shift += 7;
        if shift >= usize::BITS {
            return None;
        }
    }
}

fn av1_keyframe(data: &[u8]) -> bool {
    let mut i = 0usize;
    while i < data.len() {
        let header = data[i];
        if header & 0x80 != 0 || header & 0x01 != 0 {
            return false;
        }
        let obu_type = (header >> 3) & 0x0F;
        let has_extension = header & 0x04 != 0;
        let has_size = header & 0x02 != 0;
        i += 1;
        if has_extension {
            if i >= data.len() {
                return false;
            }
            i += 1;
        }
        let size = if has_size {
            match read_leb128(data, &mut i) {
                Some(size) => size,
                None => return false,
            }
        } else {
            data.len() - i
        };
        if size > data.len() - i {
            return false;
        }
        let payload = &data[i..i + size];
        if (obu_type == 6 || obu_type == 3) && !payload.is_empty() {
            // frame_header: show_existing_frame(1), then frame_type(2).
            let show_existing = payload[0] & 0x80 != 0;
            if show_existing {
                return false;
            }
            let frame_type = (payload[0] >> 5) & 0x03;
            return frame_type == 0;
        }
        i += size;
    }
    false
}

fn mpeg_video_keyframe(data: &[u8]) -> bool {
    // MPEG-1/2 picture_start_code 0x00000100 followed by temporal_reference
    // (10 bits) and picture_coding_type (3 bits); type 1 is an I picture.
    let mut pos = 0usize;
    while pos + 6 <= data.len() {
        if data[pos] == 0 && data[pos + 1] == 0 && data[pos + 2] == 1 && data[pos + 3] == 0 {
            // picture header bits are byte aligned after the 4-byte start code
            let b1 = data[pos + 5];
            if (b1 >> 3) & 0x07 == 1 {
                return true;
            }
        }
        pos += 1;
    }
    false
}

fn classify_private(data: &[u8]) -> Option<Codec> {
    if data.is_empty() {
        return None;
    }
    // The sync words of a DTS core frame and of an extension substream.
    if data.starts_with(&[0x7F, 0xFE, 0x80, 0x01]) || data.starts_with(&[0x64, 0x58, 0x20, 0x25]) {
        return Some(Codec::Dts);
    }
    // The sync word of AC-3, and the version that tells E-AC-3 from it.
    if let Some(&[0x0B, 0x77, _, _, _, version]) = data.get(..6) {
        return Some(if version >> 3 > 10 { Codec::Eac3 } else { Codec::Ac3 });
    }
    // AV1 low-overhead OBU stream: temporal delimiter (0x12 0x00) or
    // sequence header OBU (type 1, forbidden bit clear).
    if data.len() >= 2 && data[0] == 0x12 && data[1] == 0x00 {
        return Some(Codec::Av1);
    }
    if data.len() >= 2 && data[0] == 0x0A && data[0] & 0x01 == 0 {
        return Some(Codec::Av1);
    }
    if data[0] >> 6 == 0b10 {
        // VP9 frame marker; AV1 OBU headers have the forbidden bit clear so
        // their top two bits are 0.
        return Some(Codec::Vp9);
    }
    if data.starts_with(&[0, 0, 1]) || data.starts_with(&[0, 0, 0, 1]) {
        let mut hevc_votes = 0i32;
        let mut avc_votes = 0i32;
        for nal in annex_b_nals(data).into_iter().take(16) {
            if nal.is_empty() || nal[0] & 0x80 != 0 {
                continue;
            }
            let b0 = nal[0];
            let b1 = nal.get(1).copied().unwrap_or(0);
            // Parameter sets and access unit delimiters are decisive.
            if matches!(b0, 0x40 | 0x42 | 0x44 | 0x46) && (b1 & 0x07) == 1 {
                hevc_votes += 2;
            }
            if matches!(b0, 0x67 | 0x68 | 0x09) {
                avc_votes += 2;
            }
            if b1 & 0x07 != 0 {
                let hevc_type = (b0 >> 1) & 0x3F;
                if hevc_type < 32 {
                    // Ambiguous with AVC, weight lower than parameter sets.
                    hevc_votes += 1;
                }
            }
            let avc_type = b0 & 0x1F;
            if (1..=5).contains(&avc_type) {
                avc_votes += 1;
            }
        }
        if hevc_votes > avc_votes {
            return Some(Codec::Hevc);
        }
        if avc_votes > hevc_votes {
            return Some(Codec::Avc);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crc_section(mut section: Vec<u8>) -> Vec<u8> {
        // section contains table_id..payload without CRC; fill section_length
        // first, then append CRC.
        let len = section.len() - 3 + 4;
        section[1] = (section[1] & 0xF0) | (((len >> 8) & 0x0F) as u8);
        section[2] = (len & 0xFF) as u8;
        let crc = crc32_mpeg2(&section);
        section.extend_from_slice(&crc.to_be_bytes());
        section
    }

    pub(super) fn pat_section(programs: &[(u16, u16)]) -> Vec<u8> {
        let mut sec = vec![0x00, 0xB0, 0x00, 0x00, 0x01, 0xC1, 0x00, 0x00];
        for &(number, pid) in programs {
            sec.extend_from_slice(&number.to_be_bytes());
            sec.push(0xE0 | ((pid >> 8) as u8 & 0x1F));
            sec.push((pid & 0xFF) as u8);
        }
        crc_section(sec)
    }

    pub(super) fn pmt_section(program: u16, pcr_pid: u16, streams: &[(u8, u16, Vec<u8>)]) -> Vec<u8> {
        let mut sec = vec![
            0x02,
            0xB0,
            0x00,
            (program >> 8) as u8,
            program as u8,
            0xC1,
            0x00,
            0x00,
            0xE0 | ((pcr_pid >> 8) as u8 & 0x1F),
            (pcr_pid & 0xFF) as u8,
            0xF0,
            0x00,
        ];
        for (stream_type, pid, descriptors) in streams {
            sec.push(*stream_type);
            sec.push(0xE0 | ((pid >> 8) as u8 & 0x1F));
            sec.push((pid & 0xFF) as u8);
            sec.push(0xF0 | ((descriptors.len() >> 8) as u8 & 0x0F));
            sec.push((descriptors.len() & 0xFF) as u8);
            sec.extend_from_slice(descriptors);
        }
        crc_section(sec)
    }

    pub(super) fn packet(pid: u16, pusi: bool, cc: u8, payload: &[u8]) -> [u8; PACKET_SIZE] {
        let mut pkt = [0xFFu8; PACKET_SIZE];
        pkt[0] = SYNC_BYTE;
        pkt[1] = (if pusi { 0x40 } else { 0 }) | ((pid >> 8) as u8 & 0x1F);
        pkt[2] = (pid & 0xFF) as u8;
        let payload = &payload[..payload.len().min(184)];
        if payload.len() == 184 {
            pkt[3] = 0x10 | (cc & 0x0F);
            pkt[4..188].copy_from_slice(payload);
        } else {
            // Pad with adaptation field stuffing so trailing bytes are not
            // mistaken for elementary stream payload.
            let af_len = 183 - payload.len();
            pkt[3] = 0x30 | (cc & 0x0F);
            pkt[4] = af_len as u8;
            // flags byte 0, remaining bytes stay 0xFF stuffing
            let start = 5 + af_len;
            if af_len > 0 {
                pkt[5] = 0;
            }
            pkt[start..start + payload.len()].copy_from_slice(payload);
        }
        pkt
    }

    pub(super) fn psi_packet(pid: u16, cc: u8, section: &[u8]) -> [u8; PACKET_SIZE] {
        let mut payload = vec![0u8];
        payload.extend_from_slice(section);
        packet(pid, true, cc, &payload)
    }

    fn packet_with_adaptation(
        pid: u16,
        pusi: bool,
        cc: u8,
        adaptation: &[u8],
        payload: &[u8],
    ) -> [u8; PACKET_SIZE] {
        let mut pkt = [0xFFu8; PACKET_SIZE];
        pkt[0] = SYNC_BYTE;
        pkt[1] = (if pusi { 0x40 } else { 0 }) | ((pid >> 8) as u8 & 0x1F);
        pkt[2] = (pid & 0xFF) as u8;
        pkt[3] = 0x30 | (cc & 0x0F);
        // Pad the adaptation field so the payload ends at byte 188.
        let total_af = 183 - payload.len();
        assert!(total_af >= adaptation.len());
        pkt[4] = total_af as u8;
        pkt[5..5 + adaptation.len()].copy_from_slice(adaptation);
        let start = 5 + total_af;
        pkt[start..start + payload.len()].copy_from_slice(payload);
        pkt
    }

    fn encode_pts(prefix: u8, t: u64) -> [u8; 5] {
        [
            (prefix << 4) | ((((t >> 30) & 0x07) as u8) << 1) | 1,
            ((t >> 22) & 0xFF) as u8,
            ((((t >> 15) & 0x7F) as u8) << 1) | 1,
            ((t >> 7) & 0xFF) as u8,
            (((t & 0x7F) as u8) << 1) | 1,
        ]
    }

    pub(super) fn pes_packet(stream_id: u8, payload: &[u8], pts: Option<u64>) -> Vec<u8> {
        let mut header = Vec::new();
        let mut flags = 0u8;
        if pts.is_some() {
            flags |= 0x80;
        }
        header.extend_from_slice(&[0x80, flags, if pts.is_some() { 5 } else { 0 }]);
        if let Some(pts) = pts {
            header.extend_from_slice(&encode_pts(0b0010, pts));
        }
        let pes_len = (header.len() + payload.len()) as u16;
        let mut out = vec![0x00, 0x00, 0x01, stream_id];
        out.extend_from_slice(&pes_len.to_be_bytes());
        out.extend_from_slice(&header);
        out.extend_from_slice(payload);
        out
    }

    fn emit_pes(out: &mut Vec<u8>, pid: u16, pes: &[u8], mut cc: u8) -> u8 {
        for (i, chunk) in pes.chunks(184).enumerate() {
            out.extend_from_slice(&packet(pid, i == 0, cc, chunk));
            cc = cc.wrapping_add(1);
        }
        cc
    }

    fn ts_file(sections: &[Vec<u8>], es: &[(u16, Vec<u8>)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut pat_cc = 0u8;
        let mut pmt_cc = 0u8;
        for section in sections {
            if section[0] == 0x02 {
                out.extend_from_slice(&psi_packet(0x1000, pmt_cc, section));
                pmt_cc = pmt_cc.wrapping_add(1);
            } else {
                out.extend_from_slice(&psi_packet(0x0000, pat_cc, section));
                pat_cc = pat_cc.wrapping_add(1);
            }
        }
        for (pid, payload) in es {
            emit_pes(&mut out, *pid, payload, 0);
        }
        out
    }

    fn sample_hevc_payload() -> Vec<u8> {
        // Annex-B AUD + VPS + SPS + PPS + IDR_W_RADL (type 19).
        let mut v = Vec::new();
        for nal in [
            &[0x46u8, 0x01][..],
            &[0x40, 0x01][..],
            &[0x42, 0x01][..],
            &[0x44, 0x01][..],
            &[0x26, 0x01, 0xAA][..],
        ] {
            v.extend_from_slice(&[0, 0, 0, 1]);
            v.extend_from_slice(nal);
        }
        v
    }

    fn large_hevc_payload() -> Vec<u8> {
        let mut v = sample_hevc_payload();
        v.extend_from_slice(&[0, 0, 0, 1, 0x4e, 0x01]);
        v.resize(v.len() + 300, 0x55);
        v
    }

    fn sample_avc_payload() -> Vec<u8> {
        let mut v = Vec::new();
        for nal in [
            &[0x09u8, 0xf0][..],
            &[0x67, 0x42][..],
            &[0x68, 0xce][..],
            &[0x65, 0x88][..],
        ] {
            v.extend_from_slice(&[0, 0, 0, 1]);
            v.extend_from_slice(nal);
        }
        v
    }

    fn sample_vp9_payload() -> Vec<u8> {
        // frame_marker 10, profile 0, show_existing 0, frame_type 0 (key),
        // show_frame 1 => 0x82 (LSB-first fields).
        vec![0x82, 0x49, 0x83, 0x42]
    }

    fn sample_av1_payload() -> Vec<u8> {
        // Temporal delimiter OBU (0x12, size 0), then FRAME OBU (0x32)
        // of size 2 with show_existing=0, frame_type=KEY_FRAME (00).
        vec![0x12, 0x00, 0x32, 0x02, 0x00, 0x00]
    }

    #[test]
    fn sniff_recognizes_188_and_rejects_other_layouts_by_name() {
        let pat = pat_section(&[(1, 0x1000)]);
        let pmt = pmt_section(1, 0x100, &[(0x1B, 0x100, vec![])]);
        let pes = pes_packet(0xE0, &sample_avc_payload(), Some(90_000));
        let data = ts_file(&[pat, pmt], &[(0x100, pes)]);
        assert!(is_ts(&data));
        assert_eq!(
            sniff(&data),
            Some(Sniff {
                format: PacketFormat::Ts188,
                offset: 0
            })
        );
        Movie::open(&data).unwrap();

        // 192-byte M2TS: 4-byte prefix then a valid TS packet, repeated.
        let mut m2ts = Vec::new();
        for pkt in data.chunks_exact(PACKET_SIZE) {
            m2ts.extend_from_slice(&[0, 0, 0, 0]);
            m2ts.extend_from_slice(pkt);
        }
        assert_eq!(
            sniff(&m2ts),
            Some(Sniff {
                format: PacketFormat::M2ts192,
                offset: 0
            })
        );
        let (movie, plain) = (Movie::open(&m2ts).unwrap(), Movie::open(&data).unwrap());
        assert_eq!(movie.tracks.len(), 1);
        assert_eq!(movie.samples.len(), 1);
        assert_eq!(movie.samples[0].data, plain.samples[0].data);
        assert_eq!(movie.samples[0].pts_ns, plain.samples[0].pts_ns);
        // Offsets are those in the file, and a cut packet has a name.
        m2ts[2 * 192 + 4] = 0;
        assert_eq!(Movie::open(&m2ts).unwrap_err(), Error::LostSync(2 * 192 + 4));
        m2ts.pop();
        assert_eq!(Movie::open(&m2ts).unwrap_err(), Error::Truncated("transport packet"));

        // 204-byte packets.
        let mut rs = Vec::new();
        for pkt in data.chunks_exact(PACKET_SIZE) {
            rs.extend_from_slice(pkt);
            rs.extend_from_slice(&[0u8; 16]);
        }
        assert_eq!(
            Movie::open(&rs).unwrap_err(),
            Error::Unsupported("204-byte packets (Reed-Solomon parity)")
        );

        assert!(!is_ts(b"not a transport stream at all"));
        assert_eq!(Movie::open(b"nope").unwrap_err(), Error::NotTs);

        // A coincidental sync pattern inside another container is not TS.
        let mut fake_mp4 = data.clone();
        fake_mp4[4..8].copy_from_slice(b"ftyp");
        assert!(sniff(&fake_mp4).is_some());
        assert!(!is_ts(&fake_mp4));
    }

    #[test]
    fn parses_pat_pmt_tracks_and_pes_with_pts() {
        let pat = pat_section(&[(1, 0x1000)]);
        let pmt = pmt_section(
            1,
            0x100,
            &[(0x24, 0x100, vec![0x05, 0x04, b'H', b'E', b'V', b'C'])],
        );
        let es = sample_hevc_payload();
        let mut pes = pes_packet(0xE0, &es, Some(90_000));
        // Unbounded video PES length 0.
        pes[4] = 0;
        pes[5] = 0;
        let data = ts_file(&[pat, pmt], &[(0x100, pes)]);
        let movie = Movie::open(&data).unwrap();
        assert_eq!(movie.programs.len(), 1);
        assert_eq!(movie.programs[0].pcr_pid, 0x100);
        assert_eq!(movie.tracks.len(), 1);
        let track = &movie.tracks[0];
        assert_eq!(track.pid, 0x100);
        assert_eq!(track.kind, TrackKind::Video);
        assert_eq!(track.codec, Codec::Hevc);
        assert_eq!(track.registration, Some(*b"HEVC"));
        assert_eq!(movie.samples.len(), 1);
        let sample = &movie.samples[0];
        assert_eq!(sample.track, 0);
        assert_eq!(sample.data, es);
        assert_eq!(sample.pts_ns, Some(1_000_000_000));
        assert_eq!(sample.dts_ns, None);
        assert!(sample.keyframe);
        assert_eq!(movie.video_track().unwrap().pid, 0x100);
        assert_eq!(movie.track_index(0x100), Some(0));
        assert_eq!(movie.sample_at_or_after(0, 0), Some(0));
        assert_eq!(movie.sample_at_or_after(0, 1_000_000_001), None);
    }

    #[test]
    fn parses_multiple_programs_and_tracks_in_file_order() {
        let pat = pat_section(&[(1, 0x1000), (2, 0x1100)]);
        let pmt1 = pmt_section(1, 0x100, &[(0x1B, 0x100, vec![])]);
        let pmt2 = pmt_section(2, 0x200, &[(0x0F, 0x201, vec![])]);
        let mut data = Vec::new();
        data.extend_from_slice(&psi_packet(0x0000, 0, &pat));
        data.extend_from_slice(&psi_packet(0x1000, 0, &pmt1));
        data.extend_from_slice(&psi_packet(0x1100, 0, &pmt2));
        let avc = sample_avc_payload();
        let pmt_video = pes_packet(0xE0, &avc, Some(90_000));
        let audio_pes = pes_packet(0xC0, &[0xFF, 0xF1, 0x4C, 0x40], Some(91_000));
        let mut first = pmt_video.clone();
        first[4] = 0;
        first[5] = 0;
        for (i, chunk) in first.chunks(184).enumerate() {
            data.extend_from_slice(&packet(0x100, i == 0, i as u8, chunk));
        }
        for (i, chunk) in audio_pes.chunks(184).enumerate() {
            data.extend_from_slice(&packet(0x201, i == 0, i as u8, chunk));
        }
        let movie = Movie::open(&data).unwrap();
        assert_eq!(movie.programs.len(), 2);
        assert_eq!(movie.tracks.len(), 2);
        assert_eq!(movie.tracks[0].codec, Codec::Avc);
        assert_eq!(movie.tracks[1].codec, Codec::AacAdts);
        assert_eq!(movie.tracks[1].kind, TrackKind::Audio);
        assert_eq!(movie.samples.len(), 2);
        assert_eq!(movie.samples[0].track, 0);
        assert_eq!(movie.samples[1].track, 1);
        assert!(movie.samples[0].keyframe);
        assert_eq!(movie.audio_track().unwrap().pid, 0x201);
    }

    #[test]
    fn pmt_before_pat_resolves_and_missing_program_is_named() {
        let pat = pat_section(&[(1, 0x1000)]);
        let pmt = pmt_section(1, 0x100, &[(0x1B, 0x100, vec![])]);
        // PMT packet first, then PAT, then an elementary packet.
        let mut data = Vec::new();
        data.extend_from_slice(&psi_packet(0x1000, 0, &pmt));
        data.extend_from_slice(&psi_packet(0x0000, 0, &pat));
        let mut pes = pes_packet(0xE0, &sample_avc_payload(), Some(90_000));
        pes[4] = 0;
        pes[5] = 0;
        emit_pes(&mut data, 0x100, &pes, 0);
        let movie = Movie::open(&data).unwrap();
        assert_eq!(movie.tracks.len(), 1);
        assert_eq!(movie.tracks[0].codec, Codec::Avc);
        assert_eq!(movie.samples.len(), 1);

        // PAT alone with no PMT has no tracks.
        let pat_only = psi_packet(0x0000, 0, &pat);
        assert_eq!(Movie::open(&pat_only).unwrap_err(), Error::NoProgram);
        // A PMT that describes no elementary streams is also NoProgram.
        let empty_pmt = pmt_section(1, 0x100, &[]);
        let mut data = Vec::new();
        data.extend_from_slice(&psi_packet(0x0000, 0, &pat));
        data.extend_from_slice(&psi_packet(0x1000, 0, &empty_pmt));
        assert_eq!(Movie::open(&data).unwrap_err(), Error::NoProgram);
    }

    #[test]
    fn pmt_and_pes_split_across_packets_with_pointer_and_stuffing() {
        let pat = pat_section(&[(1, 0x1000)]);
        // Big descriptor so the PMT does not fit one TS packet.
        let mut descriptors = vec![0x05, 0x04, b'H', b'E', b'V', b'C'];
        descriptors.extend_from_slice(&[0x06, 180]);
        descriptors.resize(descriptors.len() + 180, b'A');
        let pmt = pmt_section(1, 0x100, &[(0x24, 0x100, descriptors)]);
        assert!(pmt.len() > 184);
        let mut data = Vec::new();
        data.extend_from_slice(&psi_packet(0x0000, 0, &pat));
        let mut payload = vec![0u8];
        payload.extend_from_slice(&pmt);
        for (i, chunk) in payload.chunks(184).enumerate() {
            data.extend_from_slice(&packet(0x1000, i == 0, i as u8, chunk));
        }
        let es = large_hevc_payload();
        let mut pes = pes_packet(0xE0, &es, Some(180_000));
        pes[4] = 0;
        pes[5] = 0;
        // A PES spanning several packets, the first with adaptation stuffing.
        let first = packet_with_adaptation(0x100, true, 0, &[0x00, 0xFF, 0xFF], &pes[..100]);
        data.extend_from_slice(&first);
        let mut cc = 1u8;
        for chunk in pes[100..].chunks(184) {
            data.extend_from_slice(&packet(0x100, false, cc, chunk));
            cc = cc.wrapping_add(1);
        }
        let movie = Movie::open(&data).unwrap();
        assert_eq!(movie.tracks.len(), 1);
        assert_eq!(movie.tracks[0].codec, Codec::Hevc);
        assert_eq!(movie.samples.len(), 1);
        assert_eq!(movie.samples[0].data, es);
        assert_eq!(movie.samples[0].pts_ns, Some(2_000_000_000));
    }

    #[test]
    fn multiple_sections_in_one_packet_and_bad_crc_ignored() {
        let pat = pat_section(&[(1, 0x1000)]);
        let pmt = pmt_section(1, 0x100, &[(0x1B, 0x100, vec![])]);
        // Two sections in one payload (PAT followed by something else is
        // unusual; use PAT + a second PAT with a different program).
        let pat2 = pat_section(&[(1, 0x1000), (2, 0x1100)]);
        let mut payload = vec![0u8];
        payload.extend_from_slice(&pat);
        payload.extend_from_slice(&pat2);
        let mut data = Vec::new();
        data.extend_from_slice(&packet(0x0000, true, 0, &payload));
        data.extend_from_slice(&psi_packet(0x1000, 0, &pmt));
        let movie = Movie::open(&data).unwrap();
        assert_eq!(movie.programs.len(), 2);

        // Corrupt the CRC of a PAT section: it is discarded, leaving the
        // earlier program list intact.
        let mut bad = pat.clone();
        *bad.last_mut().unwrap() ^= 0xFF;
        let mut data2 = Vec::new();
        data2.extend_from_slice(&psi_packet(0x0000, 0, &pat));
        data2.extend_from_slice(&psi_packet(0x0000, 1, &bad));
        data2.extend_from_slice(&psi_packet(0x1000, 0, &pmt));
        let movie = Movie::open(&data2).unwrap();
        assert_eq!(movie.programs.len(), 1);
    }

    #[test]
    fn adaptation_fields_pcr_opcr_splice_private_and_extension() {
        let pat = pat_section(&[(1, 0x1000)]);
        let pmt = pmt_section(1, 0x100, &[(0x24, 0x100, vec![])]);
        let es = vec![0u8, 0, 0, 1, 0x26, 0x01, 0xAA];
        let mut pes = pes_packet(0xE0, &es, Some(90_000));
        pes[4] = 0;
        pes[5] = 0;
        let mut af = vec![0u8];
        // flags: random_access | PCR | OPCR | splicing | private | extension
        af[0] = 0x40 | 0x10 | 0x08 | 0x04 | 0x02 | 0x01;
        // PCR base = 90000 (1 s), ext = 0.
        let base: u64 = 90_000;
        let b = [
            (base >> 25) as u8,
            (base >> 17) as u8,
            (base >> 9) as u8,
            (base >> 1) as u8,
            ((base & 1) << 7) as u8,
            0u8,
        ];
        af.extend_from_slice(&b);
        // OPCR = 0
        af.extend_from_slice(&[0; 6]);
        // splice_countdown
        af.push(10);
        // private data
        af.push(2);
        af.push(0xAA);
        af.push(0xBB);
        // extension
        af.push(1);
        af.push(0xCC);
        // remaining stuffing so the PES fits in the rest of the packet
        af.resize(183 - pes.len(), 0);
        let mut data = Vec::new();
        data.extend_from_slice(&psi_packet(0x0000, 0, &pat));
        data.extend_from_slice(&psi_packet(0x1000, 0, &pmt));
        data.extend_from_slice(&packet_with_adaptation(
            0x100,
            true,
            0,
            &af,
            &pes[..pes.len()],
        ));
        let movie = Movie::open(&data).unwrap();
        assert_eq!(movie.pcrs.len(), 1);
        assert_eq!(movie.pcrs[0].pid, 0x100);
        assert_eq!(movie.pcrs[0].pcr_ns, 1_000_000_000);
        assert_eq!(movie.pcrs[0].offset, 2 * PACKET_SIZE);
        assert_eq!(movie.samples.len(), 1);
        assert!(movie.samples[0].random_access);
        assert!(movie.samples[0].keyframe);
    }

    #[test]
    fn leading_padding_offsets_and_midstream_sync_loss_are_named() {
        let pat = pat_section(&[(1, 0x1000)]);
        let pmt = pmt_section(1, 0x100, &[(0x24, 0x100, vec![]), (0x0F, 0x101, vec![])]);
        let es = vec![0u8, 0, 0, 1, 0x26, 0x01, 0xAA];
        let mut pes = pes_packet(0xE0, &es, Some(90_000));
        pes[4] = 0;
        pes[5] = 0;
        let mut af = vec![0x10u8];
        let base: u64 = 90_000;
        af.extend_from_slice(&[
            (base >> 25) as u8,
            (base >> 17) as u8,
            (base >> 9) as u8,
            (base >> 1) as u8,
            ((base & 1) << 7) as u8,
            0u8,
        ]);
        af.resize(183 - pes.len(), 0);
        let mut body = Vec::new();
        body.extend_from_slice(&psi_packet(0x0000, 0, &pat));
        body.extend_from_slice(&psi_packet(0x1000, 0, &pmt));
        body.extend_from_slice(&packet_with_adaptation(0x100, true, 0, &af, &pes));
        body.extend_from_slice(&packet(0x1FFF, false, 0, &[]));
        let padding = 5usize;
        let mut padded = vec![0u8; padding];
        padded.extend_from_slice(&body);
        assert_eq!(sniff(&padded).unwrap().offset, padding);
        let movie = Movie::open(&padded).unwrap();
        assert_eq!(movie.pcrs.len(), 1);
        assert_eq!(movie.pcrs[0].offset, padding + 2 * PACKET_SIZE);

        // A packet with a broken sync byte in the middle of the stream is
        // reported as LostSync at its input offset, not as NotTs.
        let mut broken = body.clone();
        let at = 3 * PACKET_SIZE;
        broken[at] = 0;
        assert_eq!(Movie::open(&broken).unwrap_err(), Error::LostSync(at));
    }

    #[test]
    fn degradation_cases_are_named_errors() {
        let pat = pat_section(&[(1, 0x1000)]);
        let pmt = pmt_section(1, 0x100, &[(0x24, 0x100, vec![])]);
        let es = large_hevc_payload();
        let mut pes = pes_packet(0xE0, &es, Some(90_000));
        pes[4] = 0;
        pes[5] = 0;
        let base = ts_file(&[pat.clone(), pmt.clone()], &[(0x100, pes.clone())]);

        // Scrambled transport packet.
        let mut scrambled = base.clone();
        let at = 2 * PACKET_SIZE + 3;
        scrambled[at] |= 0xC0;
        assert_eq!(
            Movie::open(&scrambled).unwrap_err(),
            Error::Scrambled(0x100)
        );

        // PES scrambling control.
        let mut pes_scrambled = pes.clone();
        pes_scrambled[6] |= 0x10; // PES_scrambling_control = 1
        let data = ts_file(&[pat.clone(), pmt.clone()], &[(0x100, pes_scrambled)]);
        assert_eq!(Movie::open(&data).unwrap_err(), Error::PesScrambled(0x100));

        // Continuity counter gap without a discontinuity indicator.
        let mut gap = Vec::new();
        gap.extend_from_slice(&psi_packet(0x0000, 0, &pat));
        gap.extend_from_slice(&psi_packet(0x1000, 0, &pmt));
        let mut c = 0u8;
        for chunk in pes.chunks(184) {
            gap.extend_from_slice(&packet(0x100, c == 0, c, chunk));
            c = (c + 2) & 0x0F;
        }
        assert!(matches!(Movie::open(&gap), Err(Error::Continuity { .. })));

        // A discontinuity indicator tolerates the same CC jump.
        let mut disc = Vec::new();
        disc.extend_from_slice(&psi_packet(0x0000, 0, &pat));
        disc.extend_from_slice(&psi_packet(0x1000, 0, &pmt));
        disc.extend_from_slice(&packet(0x100, true, 0, &pes[..184]));
        // Continuity jumps from 0 to 2 with the discontinuity indicator set.
        disc.extend_from_slice(&packet_with_adaptation(
            0x100,
            false,
            2,
            &[0x80],
            &pes[184..],
        ));
        let movie = Movie::open(&disc).unwrap();
        assert_eq!(movie.samples.len(), 1);
        assert_eq!(movie.samples[0].data, es);

        // The discontinuity indicator may instead sit on an adaptation-only
        // packet; the following payload packet's CC jump is still allowed.
        let mut disc_only = Vec::new();
        disc_only.extend_from_slice(&psi_packet(0x0000, 0, &pat));
        disc_only.extend_from_slice(&psi_packet(0x1000, 0, &pmt));
        disc_only.extend_from_slice(&packet(0x100, true, 0, &pes[..184]));
        let mut adaptation_only = [0xFFu8; PACKET_SIZE];
        adaptation_only[0] = SYNC_BYTE;
        adaptation_only[1] = 0x01; // PID 0x100, no PUSI
        adaptation_only[2] = 0x00;
        adaptation_only[3] = 0x20; // adaptation field only, CC 0
        adaptation_only[4] = 183;
        adaptation_only[5] = 0x80; // discontinuity_indicator
        disc_only.extend_from_slice(&adaptation_only);
        disc_only.extend_from_slice(&packet_with_adaptation(
            0x100,
            false,
            2,
            &[0x00],
            &pes[184..],
        ));
        let movie = Movie::open(&disc_only).unwrap();
        assert_eq!(movie.samples.len(), 1);
        assert_eq!(movie.samples[0].data, es);
    }

    #[test]
    fn duplicate_transport_packet_is_ignored() {
        let pat = pat_section(&[(1, 0x1000)]);
        let pmt = pmt_section(1, 0x100, &[(0x24, 0x100, vec![])]);
        let es = large_hevc_payload();
        let mut pes = pes_packet(0xE0, &es, Some(90_000));
        pes[4] = 0;
        pes[5] = 0;
        let mut data = Vec::new();
        data.extend_from_slice(&psi_packet(0x0000, 0, &pat));
        data.extend_from_slice(&psi_packet(0x1000, 0, &pmt));
        let chunks: Vec<&[u8]> = pes.chunks(184).collect();
        let pkt = packet(0x100, true, 0, chunks[0]);
        data.extend_from_slice(&pkt);
        data.extend_from_slice(&pkt); // duplicate start packet
        for (i, chunk) in chunks.iter().skip(1).enumerate() {
            data.extend_from_slice(&packet(0x100, false, (i + 1) as u8, chunk));
        }
        let movie = Movie::open(&data).unwrap();
        assert_eq!(movie.tracks.len(), 1);
        assert_eq!(movie.samples.len(), 1);
        // The duplicate carries the PES start and was ignored, but the
        // continuation packets complete the packet.
        assert_eq!(movie.samples[0].data, es);
    }

    #[test]
    fn timestamp_unwraps_across_33_bit_wrap() {
        let pat = pat_section(&[(1, 0x1000)]);
        let pmt = pmt_section(1, 0x100, &[(0x1B, 0x100, vec![])]);
        let mut data = Vec::new();
        data.extend_from_slice(&psi_packet(0x0000, 0, &pat));
        data.extend_from_slice(&psi_packet(0x1000, 0, &pmt));
        let avc = sample_avc_payload();
        let near_wrap = (1u64 << 33) - 45_000; // 0.5 s before wrap
        let mut cc = 0u8;
        for pts in [near_wrap, 45_000] {
            let mut pes = pes_packet(0xE0, &avc, Some(pts));
            pes[4] = 0;
            pes[5] = 0;
            cc = emit_pes(&mut data, 0x100, &pes, cc);
        }
        let movie = Movie::open(&data).unwrap();
        assert_eq!(movie.samples.len(), 2);
        let first = movie.samples[0].pts_ns.unwrap();
        let second = movie.samples[1].pts_ns.unwrap();
        // Difference is one second despite the 33-bit wrap.
        let delta = second - first;
        assert!((delta - 1_000_000_000).abs() <= 1_000, "delta={delta}");
    }

    #[test]
    fn private_data_codecs_are_classified_and_keyframes_detected() {
        for (name, payload, codec, key) in [
            ("hevc", sample_hevc_payload(), Codec::Hevc, true),
            ("avc", sample_avc_payload(), Codec::Avc, true),
            ("vp9", sample_vp9_payload(), Codec::Vp9, true),
            ("av1", sample_av1_payload(), Codec::Av1, true),
        ] {
            let pat = pat_section(&[(1, 0x1000)]);
            // private data stream_type 0x06, no registration descriptor
            let pmt = pmt_section(1, 0x100, &[(0x06, 0x100, vec![])]);
            let mut pes = pes_packet(0xE0, &payload, Some(90_000));
            pes[4] = 0;
            pes[5] = 0;
            let mut data = Vec::new();
            data.extend_from_slice(&psi_packet(0x0000, 0, &pat));
            data.extend_from_slice(&psi_packet(0x1000, 0, &pmt));
            emit_pes(&mut data, 0x100, &pes, 0);
            let movie = Movie::open(&data).unwrap();
            assert_eq!(movie.tracks[0].codec, codec, "{name}");
            assert_eq!(movie.tracks[0].kind, TrackKind::Video, "{name}");
            assert_eq!(movie.samples.len(), 1, "{name}");
            assert_eq!(movie.samples[0].keyframe, key, "{name}");
            assert_eq!(movie.samples[0].data, payload, "{name}");
        }
        // Inter frames are not keyframes.
        assert!(!vp9_keyframe(&[0x86, 0, 0]));
        assert!(!avc_keyframe(&[0, 0, 1, 0x41, 0x9a]));
        assert!(!hevc_keyframe(&[0, 0, 1, 0x02, 0x01, 0xaa]));
        assert!(!av1_keyframe(&[0x12, 0x00, 0x32, 0x02, 0x20, 0x00]));
        // MPEG-1/2 picture headers: I-picture is coding type 1.
        assert!(mpeg_video_keyframe(&[0, 0, 1, 0, 0x00, 0x08]));
        assert!(!mpeg_video_keyframe(&[0, 0, 1, 0, 0x00, 0x10]));
        // A truncated picture start code must not panic.
        assert!(!mpeg_video_keyframe(&[0, 0, 1, 0, 0x00]));
    }

    #[test]
    fn dts_goes_by_type_registration_and_payload() {
        let dts = |id: &[u8; 4]| Codec::from_stream_type(0x06, Some(*id)) == Codec::Dts;
        assert!(dts(b"DTS1") && dts(b"DTS2") && dts(b"DTS3") && !dts(b"HDMV"));
        for kind in [0x82, 0x85, 0x86, 0x88, 0x8A] {
            assert_eq!(Codec::from_stream_type(kind, None), Codec::Dts);
            assert_eq!(Codec::from_stream_type(kind, Some(*b"HDMV")), Codec::Dts);
            let other = Codec::from_stream_type(kind, Some(*b"CUEI"));
            assert_eq!(other, Codec::Unknown(kind));
        }
        for sync in [[0x7F, 0xFE, 0x80, 0x01], [0x64, 0x58, 0x20, 0x25]] {
            let pat = pat_section(&[(1, 0x1000)]);
            let pmt = pmt_section(1, 0x100, &[(0x06, 0x100, vec![])]);
            let pes = pes_packet(0xBD, &sync, Some(90_000));
            let movie = Movie::open(&ts_file(&[pat, pmt], &[(0x100, pes)])).unwrap();
            assert_eq!(movie.audio_track().unwrap().codec, Codec::Dts);
        }
    }

    #[test]
    fn crc32_mpeg2_known_answer() {
        assert_eq!(crc32_mpeg2(b"123456789"), 0x0376_E6E7);
    }

    #[test]
    fn owned_movie_opens_file_and_matches_buffer() {
        let pat = pat_section(&[(1, 0x1000)]);
        let pmt = pmt_section(1, 0x100, &[(0x1B, 0x100, vec![])]);
        let es = sample_avc_payload();
        let mut pes = pes_packet(0xE0, &es, Some(90_000));
        pes[4] = 0;
        pes[5] = 0;
        let data = ts_file(&[pat, pmt], &[(0x100, pes)]);
        let owned = OwnedMovie::open(data.clone()).unwrap();
        assert_eq!(owned.tracks().len(), 1);
        assert_eq!(owned.samples().len(), 1);
        let path = std::env::temp_dir().join(format!(
            "oc-ts-{}-{}.ts",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, &data).unwrap();
        let from_file = OwnedMovie::open_file(path.to_str().unwrap()).unwrap();
        assert_eq!(from_file.samples()[0].data, es);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn mutated_files_never_panic() {
        let pat = pat_section(&[(1, 0x1000)]);
        let pmt = pmt_section(
            1,
            0x100,
            &[(0x24, 0x100, vec![0x05, 0x04, b'H', b'E', b'V', b'C'])],
        );
        let es = sample_hevc_payload();
        let mut pes = pes_packet(0xE0, &es, Some(90_000));
        pes[4] = 0;
        pes[5] = 0;
        let data = ts_file(&[pat, pmt], &[(0x100, pes)]);
        let mut seed = 0x1234_5678u64;
        for _ in 0..2000 {
            let mut copy = data.clone();
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let count = 1 + (seed as usize >> 33) % 8;
            for _ in 0..count {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let at = (seed as usize >> 17) % copy.len();
                copy[at] ^= (seed as u8) | 1;
            }
            let _ = Movie::open(&copy);
        }
    }
}
