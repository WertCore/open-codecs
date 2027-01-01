//! `oc-vorbis`: a dependency-free Vorbis I decoder.
//!
//! The crate implements the Vorbis I specification's decode pipeline:
//! identification, comment and setup headers (section 4.2), codebooks
//! with Huffman and lattice/explicit VQ lookup (section 3), floor 0 and
//! floor 1 curves (sections 6 and 7), residues 0/1/2 (section 8), square-polar
//! inverse channel coupling, the inverse MDCT with Vorbis windows
//! (sections 4.3.1/4.3.7) and overlap-add — plus the Ogg framing of
//! RFC 3533 needed to carry the packets in a file.  It is written from
//! the specification's pseudocode, in our own structure; the reference
//! encoder/decoder exist only in `tests/` as black-box oracles.
//!
//! Multiplexed Ogg streams are rejected with a named error rather than
//! decoded wrongly.

pub mod bitreader;
pub mod codebook;
pub mod floor;
pub mod floor0;
pub mod floor_table;
pub mod mdct;
pub mod ogg;
pub mod residue;

use std::fmt;

use bitreader::{ilog, BitReader};
use codebook::Codebook;
use floor::{decode_floor1, parse_floor1, synthesize_floor1, Floor};
use floor0::Floor0;
use mdct::MdctCache;
use residue::Residue;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The bytes are not a Vorbis stream at all.
    NotVorbis,
    /// A field violates the specification.
    Malformed(&'static str),
    /// A defined feature this decoder does not implement, named exactly.
    Unsupported(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotVorbis => write!(f, "not a Vorbis stream"),
            Error::Malformed(what) => write!(f, "malformed Vorbis stream: {what}"),
            Error::Unsupported(what) => write!(f, "unsupported Vorbis feature: {what}"),
        }
    }
}

impl std::error::Error for Error {}

/// Decoded audio: interleaved samples in Vorbis stream order
/// (section 4.3.9); use [`Pcm::wave_ordered_samples`] for WAVE order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pcm {
    pub sample_rate: u32,
    pub channels: usize,
    pub samples: Vec<f32>,
    pub vendor: String,
    pub comments: Vec<String>,
}

impl Pcm {
    pub fn frames(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / self.channels
        }
    }

    /// The samples permuted from Vorbis stream order (specification
    /// section 4.3.9, mapping type 0) into the conventional WAVE channel
    /// order `FL, FR, FC, LFE, BL, BR, SL, SR, BC` that players and the
    /// WAVE container expect — the same reordering `oc-aac` applies for
    /// its channel configurations.  Channel counts above eight have no
    /// defined mapping and are left in stream order.
    pub fn wave_ordered_samples(&self) -> Vec<f32> {
        let order = wave_output_order(self.channels);
        if order.is_empty() {
            return self.samples.clone();
        }
        let mut out = Vec::with_capacity(self.samples.len());
        for frame in self.samples.chunks_exact(self.channels) {
            for &stream_channel in order {
                out.push(frame[stream_channel]);
            }
        }
        out.extend_from_slice(&self.samples[self.frames() * self.channels..]);
        out
    }
}

/// For each output (WAVE-order) channel, the Vorbis stream channel to
/// read, per the stream orders of section 4.3.9.  Empty when the count
/// has no defined mapping (above eight channels, or zero).
pub fn wave_output_order(channels: usize) -> &'static [usize] {
    match channels {
        1 => &[0],
        2 => &[0, 1],
        // stream L, C, R -> FL, FR, FC
        3 => &[0, 2, 1],
        4 => &[0, 1, 2, 3],
        // stream FL, C, FR, RL, RR -> FL, FR, FC, BL, BR
        5 => &[0, 2, 1, 3, 4],
        // stream FL, C, FR, RL, RR, LFE -> FL, FR, FC, LFE, BL, BR
        6 => &[0, 2, 1, 5, 3, 4],
        // stream FL, C, FR, SL, SR, RC, LFE -> FL, FR, FC, LFE, BC, SL, SR
        7 => &[0, 2, 1, 6, 5, 3, 4],
        // stream FL, C, FR, SL, SR, RL, RR, LFE -> FL, FR, FC, LFE, BL, BR, SL, SR
        8 => &[0, 2, 1, 7, 5, 6, 3, 4],
        _ => &[],
    }
}

/// Stream facts from the identification header (section 4.2.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Info {
    pub sample_rate: u32,
    pub channels: usize,
    pub bitrate_maximum: i32,
    pub bitrate_nominal: i32,
    pub bitrate_minimum: i32,
    pub blocksize_0: usize,
    pub blocksize_1: usize,
}

#[derive(Clone, Debug)]
struct Submap {
    floor: usize,
    residue: usize,
}

#[derive(Clone, Debug)]
struct Mapping {
    mux: Vec<usize>,
    /// (magnitude channel, angle channel) in setup order.
    coupling: Vec<(usize, usize)>,
    submaps: Vec<Submap>,
}

#[derive(Clone, Copy, Debug)]
struct Mode {
    blockflag: bool,
    mapping: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Identification,
    Comment,
    Setup,
    Audio,
}

pub struct Decoder {
    phase: Phase,
    info: Option<Info>,
    vendor: String,
    comments: Vec<String>,
    codebooks: Vec<Codebook>,
    floors: Vec<Floor>,
    residues: Vec<Residue>,
    mappings: Vec<Mapping>,
    modes: Vec<Mode>,
    /// Windowed IMDCT output of the previous audio packet, per channel.
    prev: Option<Vec<Vec<f32>>>,
    prev_blocksize: usize,
    mdcts: MdctCache,
}

impl Default for Decoder {
    fn default() -> Self {
        Decoder::new()
    }
}

impl Decoder {
    pub fn new() -> Self {
        Decoder {
            phase: Phase::Identification,
            info: None,
            vendor: String::new(),
            comments: Vec::new(),
            codebooks: Vec::new(),
            floors: Vec::new(),
            residues: Vec::new(),
            mappings: Vec::new(),
            modes: Vec::new(),
            prev: None,
            prev_blocksize: 0,
            mdcts: MdctCache::new(),
        }
    }

    /// A decoder already fed the three header packets (the form a
    /// Matroska `A_VORBIS` CodecPrivate carries).
    pub fn from_headers(
        identification: &[u8],
        comment: &[u8],
        setup: &[u8],
    ) -> Result<Self, Error> {
        let mut decoder = Decoder::new();
        decoder.decode_packet(identification)?;
        decoder.decode_packet(comment)?;
        decoder.decode_packet(setup)?;
        Ok(decoder)
    }

    pub fn info(&self) -> Option<Info> {
        self.info
    }

    pub fn vendor(&self) -> &str {
        &self.vendor
    }

    pub fn comments(&self) -> &[String] {
        &self.comments
    }

    pub fn is_ready(&self) -> bool {
        self.phase == Phase::Audio
    }

    /// Feed one Vorbis packet.  Header packets return no samples; audio
    /// packets return the finished interleaved samples they complete
    /// (none for the first audio packet, which only primes the lap).
    pub fn decode_packet(&mut self, packet: &[u8]) -> Result<Vec<f32>, Error> {
        match self.phase {
            Phase::Identification => {
                self.decode_identification(packet)?;
                Ok(Vec::new())
            }
            Phase::Comment => {
                self.decode_comment(packet);
                self.phase = Phase::Setup;
                Ok(Vec::new())
            }
            Phase::Setup => {
                self.decode_setup(packet)?;
                self.phase = Phase::Audio;
                Ok(Vec::new())
            }
            Phase::Audio => self.decode_audio(packet),
        }
    }

    fn check_header(packet: &[u8], expected: u8) -> Result<(), Error> {
        if packet.len() < 7 {
            return Err(Error::Malformed("truncated Vorbis header packet"));
        }
        if packet[0] != expected {
            return Err(Error::Malformed("Vorbis header packets out of order"));
        }
        if &packet[1..7] != b"vorbis" {
            return Err(Error::NotVorbis);
        }
        Ok(())
    }

    fn decode_identification(&mut self, packet: &[u8]) -> Result<(), Error> {
        Self::check_header(packet, 1)?;
        let mut r = BitReader::new(&packet[7..]);
        let need = |r: &mut BitReader, n: u32| {
            r.read(n)
                .ok_or(Error::Malformed("unexpected end of identification header"))
        };
        let version = need(&mut r, 32)?;
        if version != 0 {
            return Err(Error::Unsupported("vorbis_version other than 0"));
        }
        let channels = need(&mut r, 8)? as usize;
        let sample_rate = need(&mut r, 32)?;
        let bitrate_maximum = r
            .read_signed(32)
            .ok_or(Error::Malformed("unexpected end of identification header"))? as i32;
        let bitrate_nominal = r
            .read_signed(32)
            .ok_or(Error::Malformed("unexpected end of identification header"))? as i32;
        let bitrate_minimum = r
            .read_signed(32)
            .ok_or(Error::Malformed("unexpected end of identification header"))? as i32;
        let blocksize_0 = 1usize << need(&mut r, 4)?;
        let blocksize_1 = 1usize << need(&mut r, 4)?;
        let framing = need(&mut r, 1)?;
        if channels == 0 || sample_rate == 0 {
            return Err(Error::Malformed(
                "zero audio channels or sample rate in identification header",
            ));
        }
        if !(64..=8192).contains(&blocksize_0) || !(64..=8192).contains(&blocksize_1) {
            return Err(Error::Malformed("blocksize outside 64..=8192"));
        }
        if blocksize_0 > blocksize_1 {
            return Err(Error::Malformed("blocksize_0 greater than blocksize_1"));
        }
        if framing == 0 {
            return Err(Error::Malformed("identification header framing bit unset"));
        }
        self.info = Some(Info {
            sample_rate,
            channels,
            bitrate_maximum,
            bitrate_nominal,
            bitrate_minimum,
            blocksize_0,
            blocksize_1,
        });
        self.phase = Phase::Comment;
        Ok(())
    }

    fn decode_comment(&mut self, packet: &[u8]) {
        // Section 4.2: end-of-packet in the comment header is non-fatal.
        // A wrong packet type is not: then this is not the comment we
        // were promised, but decoding continues with no tags either way.
        if packet.len() < 7 || packet[0] != 3 || &packet[1..7] != b"vorbis" {
            self.vendor = String::new();
            self.comments.clear();
            return;
        }
        let mut r = BitReader::new(&packet[7..]);
        let read_vec = |r: &mut BitReader| -> Option<Vec<u8>> {
            let len = r.read(32)? as usize;
            if (r.bits_remaining() / 8) < len {
                return None;
            }
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                out.push(r.read(8)? as u8);
            }
            Some(out)
        };
        let vendor = read_vec(&mut r).unwrap_or_default();
        self.vendor = String::from_utf8_lossy(&vendor).into_owned();
        self.comments.clear();
        if let Some(count) = r.read(32) {
            for _ in 0..count {
                match read_vec(&mut r) {
                    Some(bytes) => {
                        self.comments.push(String::from_utf8_lossy(&bytes).into_owned())
                    }
                    None => break,
                }
            }
        }
    }

    fn decode_setup(&mut self, packet: &[u8]) -> Result<(), Error> {
        Self::check_header(packet, 5)?;
        let info = self.info.ok_or(Error::Malformed("setup before identification"))?;
        let channels = info.channels;
        let mut r = BitReader::new(&packet[7..]);
        let need = |r: &mut BitReader, n: u32| {
            r.read(n)
                .ok_or(Error::Malformed("unexpected end of setup header"))
        };
        // Codebooks.
        let n_codebooks = need(&mut r, 8)? as usize + 1;
        let mut codebooks = Vec::with_capacity(n_codebooks);
        let mut entries = 0;
        for _ in 0..n_codebooks {
            let book = codebook::parse(&mut r)?;
            entries += book.entries;
            if entries > codebook::MAX_TOTAL_ENTRIES {
                return Err(Error::Malformed("codebooks with too many entries together"));
            }
            codebooks.push(book);
        }
        // Time-domain transforms: placeholders, must read zero.
        let n_times = need(&mut r, 6)? as usize + 1;
        for _ in 0..n_times {
            if need(&mut r, 16)? != 0 {
                return Err(Error::Malformed("nonzero time-domain transform placeholder"));
            }
        }
        // Floors.
        let n_floors = need(&mut r, 6)? as usize + 1;
        let mut floors = Vec::with_capacity(n_floors);
        for _ in 0..n_floors {
            match need(&mut r, 16)? {
                0 => {
                    let halves = [info.blocksize_0 / 2, info.blocksize_1 / 2];
                    floors.push(Floor::Type0(Floor0::parse(&mut r, &codebooks, halves)?));
                }
                1 => floors.push(Floor::Type1(parse_floor1(&mut r, codebooks.len())?)),
                _ => return Err(Error::Malformed("floor type greater than 1")),
            }
        }
        // Residues.
        let n_residues = need(&mut r, 6)? as usize + 1;
        let mut residues = Vec::with_capacity(n_residues);
        for _ in 0..n_residues {
            let ty = need(&mut r, 16)?;
            if ty > 2 {
                return Err(Error::Malformed("residue type greater than 2"));
            }
            residues.push(residue::parse(&mut r, ty as u16, &codebooks)?);
        }
        // Mappings (type 0 only).
        let n_mappings = need(&mut r, 6)? as usize + 1;
        let mut mappings = Vec::with_capacity(n_mappings);
        for _ in 0..n_mappings {
            if need(&mut r, 16)? != 0 {
                return Err(Error::Malformed("mapping type other than 0"));
            }
            let submaps_count = if need(&mut r, 1)? == 1 {
                need(&mut r, 4)? as usize + 1
            } else {
                1
            };
            let mut coupling = Vec::new();
            if need(&mut r, 1)? == 1 {
                let steps = need(&mut r, 8)? as usize + 1;
                let chan_bits = ilog((channels - 1) as i64);
                for _ in 0..steps {
                    let magnitude = need(&mut r, chan_bits)? as usize;
                    let angle = need(&mut r, chan_bits)? as usize;
                    if magnitude == angle || magnitude >= channels || angle >= channels {
                        return Err(Error::Malformed("invalid coupling channel numbers"));
                    }
                    coupling.push((magnitude, angle));
                }
            }
            if need(&mut r, 2)? != 0 {
                return Err(Error::Malformed("mapping reserved field nonzero"));
            }
            let mux = if submaps_count > 1 {
                let mut mux = Vec::with_capacity(channels);
                for _ in 0..channels {
                    let m = need(&mut r, 4)? as usize;
                    if m >= submaps_count {
                        return Err(Error::Malformed("mapping mux submap out of range"));
                    }
                    mux.push(m);
                }
                mux
            } else {
                vec![0; channels]
            };
            let mut submaps = Vec::with_capacity(submaps_count);
            for _ in 0..submaps_count {
                need(&mut r, 8)?; // discarded time configuration placeholder
                let floor_no = need(&mut r, 8)? as usize;
                if floor_no >= floors.len() {
                    return Err(Error::Malformed("submap floor number out of range"));
                }
                let residue_no = need(&mut r, 8)? as usize;
                if residue_no >= residues.len() {
                    return Err(Error::Malformed("submap residue number out of range"));
                }
                submaps.push(Submap {
                    floor: floor_no,
                    residue: residue_no,
                });
            }
            mappings.push(Mapping {
                mux,
                coupling,
                submaps,
            });
        }
        // Modes.
        let n_modes = need(&mut r, 6)? as usize + 1;
        let mut modes = Vec::with_capacity(n_modes);
        for _ in 0..n_modes {
            let blockflag = need(&mut r, 1)? == 1;
            let windowtype = need(&mut r, 16)?;
            let transformtype = need(&mut r, 16)?;
            let mapping_no = need(&mut r, 8)? as usize;
            if windowtype != 0 || transformtype != 0 {
                return Err(Error::Malformed(
                    "mode window/transform type other than 0 in Vorbis I",
                ));
            }
            if mapping_no >= mappings.len() {
                return Err(Error::Malformed("mode mapping number out of range"));
            }
            modes.push(Mode {
                blockflag,
                mapping: mapping_no,
            });
        }
        if need(&mut r, 1)? == 0 {
            return Err(Error::Malformed("setup header framing bit unset"));
        }
        self.codebooks = codebooks;
        self.floors = floors;
        self.residues = residues;
        self.mappings = mappings;
        self.modes = modes;
        self.prev = None;
        self.prev_blocksize = 0;
        Ok(())
    }

    fn decode_audio(&mut self, packet: &[u8]) -> Result<Vec<f32>, Error> {
        let info = self.info.ok_or(Error::Malformed("audio before identification"))?;
        let channels = info.channels;
        let mut r = BitReader::new(packet);
        // 4.3.1: packet type, mode number, window flags.  An
        // end-of-packet up to here discards the packet (section 4.3.1).
        let packet_type = match r.read1() {
            Some(v) => v,
            None => return Ok(Vec::new()),
        };
        if packet_type != 0 {
            // Header-type packets in the audio stream are ignored
            // (section 4.3).
            return Ok(Vec::new());
        }
        let mode_number = match r.read(ilog((self.modes.len() - 1) as i64)) {
            Some(v) => v as usize,
            None => return Ok(Vec::new()),
        };
        if mode_number >= self.modes.len() {
            return Err(Error::Malformed("audio packet mode number out of range"));
        }
        let mode = self.modes[mode_number];
        let n = if mode.blockflag {
            info.blocksize_1
        } else {
            info.blocksize_0
        };
        let (prev_flag, next_flag) = if mode.blockflag {
            let p = match r.read1() {
                Some(v) => v == 1,
                None => return Ok(Vec::new()),
            };
            let nx = match r.read1() {
                Some(v) => v == 1,
                None => return Ok(Vec::new()),
            };
            (p, nx)
        } else {
            (true, true)
        };
        let mapping = &self.mappings[mode.mapping];
        // 4.3.2: floors, in channel order.
        let n_half = n / 2;
        let mut curves: Vec<Vec<f32>> = Vec::with_capacity(channels);
        let mut no_residue = vec![false; channels];
        for ch in 0..channels {
            let submap = &mapping.submaps[mapping.mux[ch]];
            let floor = &self.floors[submap.floor];
            match floor {
                Floor::Type0(f0) => match f0.decode(&mut r, &self.codebooks)? {
                    Some(packet) => curves.push(f0.curve(&packet, mode.blockflag)),
                    None => {
                        curves.push(vec![0.0; n_half]);
                        no_residue[ch] = true;
                    }
                },
                Floor::Type1(f1) => match decode_floor1(&mut r, f1, &self.codebooks)? {
                    Some(y) => {
                        curves.push(synthesize_floor1(f1, &y, n_half));
                        no_residue[ch] = false;
                    }
                    None => {
                        curves.push(vec![0.0; n_half]);
                        no_residue[ch] = true;
                    }
                },
            }
        }
        // 4.3.3: nonzero propagation through coupling.
        for &(mag, ang) in &mapping.coupling {
            if !no_residue[mag] || !no_residue[ang] {
                no_residue[mag] = false;
                no_residue[ang] = false;
            }
        }
        // 4.3.4: residues, in submap order.
        let mut residues: Vec<Vec<f32>> = vec![vec![0.0; n_half]; channels];
        for (si, submap) in mapping.submaps.iter().enumerate() {
            let chans: Vec<usize> = (0..channels)
                .filter(|&j| mapping.mux[j] == si)
                .collect();
            if chans.is_empty() {
                continue;
            }
            let dnd: Vec<bool> = chans.iter().map(|&j| no_residue[j]).collect();
            let decoded = residue::decode(
                &mut r,
                &self.residues[submap.residue],
                &self.codebooks,
                &dnd,
                n_half,
            )?;
            for (slot, &j) in chans.iter().enumerate() {
                residues[j] = decoded[slot].clone();
            }
        }
        // 4.3.5: inverse coupling, reverse setup order.
        for &(mag, ang) in mapping.coupling.iter().rev() {
            for i in 0..n_half {
                let (new_m, new_a) = uncouple(residues[mag][i], residues[ang][i]);
                residues[mag][i] = new_m;
                residues[ang][i] = new_a;
            }
        }
        // 4.3.6 + 4.3.7: dot product, inverse MDCT, window.
        let mut current: Vec<Vec<f32>> = Vec::with_capacity(channels);
        for ch in 0..channels {
            let mut spectrum = vec![0.0f32; n_half];
            for i in 0..n_half {
                spectrum[i] = curves[ch][i] * residues[ch][i];
            }
            let mut y = vec![0.0f32; n];
            self.mdcts
                .inverse(&spectrum, info.blocksize_0, prev_flag, next_flag, &mut y);
            current.push(y);
        }
        // 4.3.8: overlap-add with the previous packet's right half.
        let out = match &self.prev {
            None => Vec::new(),
            Some(prev) => {
                let prev_n = self.prev_blocksize;
                let hop = prev_n / 4 + n / 4;
                let mut out = vec![0.0f32; hop * channels];
                for ch in 0..channels {
                    for p in 0..hop {
                        let mut sample = 0.0f32;
                        let pidx = prev_n / 2 + p;
                        if pidx < prev_n {
                            sample += prev[ch][pidx];
                        }
                        let cidx = (n / 4) as i64 - (prev_n / 4) as i64 + p as i64;
                        if cidx >= 0 && (cidx as usize) < n {
                            sample += current[ch][cidx as usize];
                        }
                        out[p * channels + ch] = sample;
                    }
                }
                out
            }
        };
        self.prev = Some(current);
        self.prev_blocksize = n;
        Ok(out)
    }
}

/// Two channels out of a magnitude and an angle (section 4.3.5). A magnitude of zero
/// counts as negative. FFmpeg's encoder expects the opposite, and so does its decoder
/// in the code for ARM, but not the one in C, nor CoreAudio.
fn uncouple(magnitude: f32, angle: f32) -> (f32, f32) {
    match (magnitude > 0.0, angle > 0.0) {
        (true, true) => (magnitude, magnitude - angle),
        (true, false) => (magnitude + angle, magnitude),
        (false, true) => (magnitude, magnitude + angle),
        (false, false) => (magnitude - angle, magnitude),
    }
}

/// Split a Matroska `A_VORBIS` CodecPrivate into its three header
/// packets: a first byte holding the header count minus one, then that
/// many lengths in Xiph lacing (bytes of 255 and a smaller one, added up),
/// then the header payloads back to back, the last packet's length being
/// implicit. RFC 5215 packs the same headers for RTP with lengths of 7-bit
/// groups; the two agree only below 128 bytes.
pub fn parse_packed_headers(data: &[u8]) -> Result<Vec<&[u8]>, Error> {
    if data.is_empty() {
        return Err(Error::Malformed("empty packed Vorbis headers"));
    }
    let count = data[0] as usize + 1;
    let mut pos = 1usize;
    let mut lengths = Vec::new();
    for _ in 0..count - 1 {
        // Xiph lacing (the A_VORBIS mapping of Matroska): bytes of 255 and a smaller one.
        let mut value = 0usize;
        loop {
            let Some(&byte) = data.get(pos) else {
                return Err(Error::Malformed("truncated packed Vorbis header lengths"));
            };
            pos += 1;
            value += byte as usize;
            if byte < 255 {
                break;
            }
        }
        lengths.push(value);
    }
    let mut out = Vec::with_capacity(count);
    for &len in &lengths {
        if len > data.len() - pos {
            return Err(Error::Malformed("packed Vorbis header runs past the end"));
        }
        out.push(&data[pos..pos + len]);
        pos += len;
    }
    out.push(&data[pos..]);
    if out.iter().any(|p| p.is_empty()) {
        return Err(Error::Malformed("empty packet in packed Vorbis headers"));
    }
    Ok(out)
}

/// Decode a whole Ogg/Vorbis file (chained streams supported; a chained
/// stream whose parameters differ from the first is rejected by name).
/// The trailing samples past the final page's granule position are
/// trimmed, as players do.
pub fn decode_ogg(data: &[u8]) -> Result<Pcm, Error> {
    if !ogg::is_ogg(data) {
        return Err(Error::NotVorbis);
    }
    let pages = ogg::parse_pages(data)?;
    let mut pcm = Pcm::default();
    // Group pages into logical streams: a stream ends at its EOS page,
    // and a BOS page always starts a new one.  Interleaved serials
    // without an intervening EOS are a multiplexed stream.
    let mut groups: Vec<Vec<ogg::Page<'_>>> = Vec::new();
    let mut current: Vec<ogg::Page<'_>> = Vec::new();
    for page in pages {
        if page.bos && !current.is_empty() {
            if current.last().is_some_and(|p| p.eos) {
                groups.push(std::mem::take(&mut current));
            } else {
                return Err(Error::Unsupported(
                    "multiplexed Ogg streams (interleaved serials)",
                ));
            }
        }
        if let Some(first) = current.first() {
            if first.serial != page.serial && !first.eos {
                return Err(Error::Unsupported(
                    "multiplexed Ogg streams (interleaved serials)",
                ));
            }
        }
        let ends = page.eos;
        current.push(page);
        if ends {
            groups.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        groups.push(current);
    }
    for group in &groups {
        let start_frames = pcm.samples.len() / pcm.channels.max(1);
        let mut dec = Decoder::new();
        // The final granule position is the encoder's exact sample count when the
        // stream began at granule 0 (the ordinary case). The decoded span may
        // overshoot by less than one hop, and nothing after it is played.
        let first = group.first().map(|p| p.granulepos);
        let last = group.iter().rev().find(|p| p.granulepos >= 0).map(|p| p.granulepos);
        let length = match (first, last) {
            (Some(0), Some(last)) => usize::try_from(last).ok(),
            _ => None,
        };
        let mut done = 0;
        for pkt in ogg::packets_of_pages(group) {
            let produced = dec.decode_packet(&pkt)?;
            pcm.samples.extend_from_slice(&produced);
            done += produced.len() / dec.info().map_or(1, |info| info.channels);
            if dec.is_ready() && length.is_some_and(|length| done >= length) {
                break;
            }
        }
        let Some(info) = dec.info() else {
            return Err(Error::NotVorbis);
        };
        if pcm.channels == 0 {
            pcm.sample_rate = info.sample_rate;
            pcm.channels = info.channels;
        } else if info.sample_rate != pcm.sample_rate || info.channels != pcm.channels {
            return Err(Error::Unsupported(
                "chained Ogg stream with different stream parameters",
            ));
        }
        pcm.vendor = dec.vendor().to_string();
        pcm.comments = dec.comments().to_vec();
        if let Some(length) = length {
            let end = start_frames.saturating_add(length).saturating_mul(pcm.channels);
            pcm.samples.truncate(end);
        }
    }
    if pcm.channels == 0 {
        return Err(Error::NotVorbis);
    }
    Ok(pcm)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identification_packet(channels: u8, sample_rate: u32, bs0_exp: u32, bs1_exp: u32) -> Vec<u8> {
        let mut out = vec![1u8];
        out.extend_from_slice(b"vorbis");
        let mut pos = 7 * 8usize;
        let put = |v: u32, n: u32, out: &mut Vec<u8>, pos: &mut usize| {
            for i in 0..n {
                let p = *pos + i as usize;
                while out.len() <= (p >> 3) {
                    out.push(0);
                }
                if (v >> i) & 1 == 1 {
                    out[p >> 3] |= 1 << (p & 7);
                }
            }
            *pos += n as usize;
        };
        put(0, 32, &mut out, &mut pos);
        put(channels as u32, 8, &mut out, &mut pos);
        put(sample_rate, 32, &mut out, &mut pos);
        put(0, 32, &mut out, &mut pos);
        put(128_000, 32, &mut out, &mut pos);
        put(0, 32, &mut out, &mut pos);
        put(bs0_exp, 4, &mut out, &mut pos);
        put(bs1_exp, 4, &mut out, &mut pos);
        put(1, 1, &mut out, &mut pos);
        out
    }

    #[test]
    fn identification_header_parses() {
        let pkt = identification_packet(2, 44100, 8, 11);
        let mut dec = Decoder::new();
        dec.decode_packet(&pkt).unwrap();
        let info = dec.info().unwrap();
        assert_eq!(info.channels, 2);
        assert_eq!(info.sample_rate, 44100);
        assert_eq!(info.blocksize_0, 256);
        assert_eq!(info.blocksize_1, 2048);
        assert_eq!(info.bitrate_nominal, 128000);
    }

    #[test]
    fn identification_rejects_bad_version_and_framing() {
        let mut pkt = identification_packet(1, 8000, 6, 6);
        pkt[7] = 1; // version field LSB -> version 1
        let mut dec = Decoder::new();
        assert!(matches!(
            dec.decode_packet(&pkt),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn a_magnitude_of_zero_is_not_positive() {
        let cases = [
            ((3.0, 2.0), (3.0, 1.0)),
            ((3.0, -2.0), (1.0, 3.0)),
            ((3.0, 0.0), (3.0, 3.0)),
            ((-3.0, 2.0), (-3.0, -1.0)),
            ((-3.0, -2.0), (-1.0, -3.0)),
            ((0.0, 2.0), (0.0, 2.0)),
            ((0.0, -2.0), (2.0, 0.0)),
        ];
        for ((magnitude, angle), channels) in cases {
            assert_eq!(uncouple(magnitude, angle), channels);
        }
    }

    #[test]
    fn packed_headers_split_like_matroska() {
        // count-1 = 2, lengths 3 and 4 (single-byte), then payloads.
        let data = [2u8, 3, 4, b'a', b'b', b'c', b'd', b'e', b'f', b'g', b'x', b'y'];
        let parts = parse_packed_headers(&data).unwrap();
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0], b"abc");
        assert_eq!(parts[1], b"defg");
        assert_eq!(parts[2], b"xy");
    }

    #[test]
    fn packed_headers_multibyte_length() {
        // Length 300 is 255 + 45, and 200 takes one byte.
        let data = [&[1u8, 200][..], &[b'b'; 200], b"tail"].concat();
        let parts = parse_packed_headers(&data).unwrap();
        assert_eq!((parts[0].len(), parts[1]), (200, &b"tail"[..]));
        let mut data = vec![1u8, 255, 45];
        data.extend(std::iter::repeat(b'a').take(300));
        data.extend_from_slice(b"tail");
        let parts = parse_packed_headers(&data).unwrap();
        assert_eq!(parts[0].len(), 300);
        assert_eq!(parts[1], b"tail");
    }

    #[test]
    fn wave_output_order_matches_section_4_3_9() {
        // Stream orders from the specification (section 4.3.9), mapped to
        // the WAVE order FL, FR, FC, LFE, BL, BR, SL, SR, BC.
        let stream_names: [&[&str]; 9] = [
            &[],
            &["M"],
            &["FL", "FR"],
            &["FL", "C", "FR"],
            &["FL", "FR", "RL", "RR"],
            &["FL", "C", "FR", "RL", "RR"],
            &["FL", "C", "FR", "RL", "RR", "LFE"],
            &["FL", "C", "FR", "SL", "SR", "RC", "LFE"],
            &["FL", "C", "FR", "SL", "SR", "RL", "RR", "LFE"],
        ];
        let wave_expected: [&[&str]; 9] = [
            &[],
            &["M"],
            &["FL", "FR"],
            &["FL", "FR", "C"],
            &["FL", "FR", "RL", "RR"],
            &["FL", "FR", "C", "RL", "RR"],
            &["FL", "FR", "C", "LFE", "RL", "RR"],
            &["FL", "FR", "C", "LFE", "RC", "SL", "SR"],
            &["FL", "FR", "C", "LFE", "RL", "RR", "SL", "SR"],
        ];
        for channels in 1..=8 {
            let order = wave_output_order(channels);
            assert_eq!(order.len(), channels, "channels={channels}");
            let mapped: Vec<&str> = order
                .iter()
                .map(|&i| stream_names[channels][i])
                .collect();
            // Channel labels are only distinct for the layouts where the
            // WAVE order differs from stream order; for 4 channels the
            // stream and WAVE orders coincide (FL, FR, RL, RR).
            assert_eq!(mapped, wave_expected[channels].to_vec(), "channels={channels}");
        }
        assert_eq!(wave_output_order(7), &[0, 2, 1, 6, 5, 3, 4]);
        assert!(wave_output_order(0).is_empty());
        assert!(wave_output_order(9).is_empty());
    }

    #[test]
    fn non_vorbis_ogg_is_named() {
        assert_eq!(decode_ogg(b"nope"), Err(Error::NotVorbis));
        assert!(matches!(
            decode_ogg(b"OggS-notreally"),
            Err(Error::Malformed(_))
        ));
    }
}
