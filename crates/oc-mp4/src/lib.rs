//! Minimal dependency-free ISO BMFF (MP4) demuxer tuned for HEVC video tracks.
//!
//! Only the box headers and the moov box are parsed up front, then individual
//! samples are read on demand, which keeps memory flat for multi-gigabyte files.

pub mod bytes;
mod fragment;
pub mod hvcc;
pub mod mux;

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};

use bytes::{find_child, find_children, fourcc, Buf};
use fragment::Fragments;
use hvcc::SampleEntry;

pub type Result<T> = io::Result<T>;

/// One `elst` entry: a presentation edit for a track.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Edit {
    /// Duration of the edit in movie timescale units (0 means "until next edit").
    pub segment_duration: u64,
    /// Start of the edit in the track's media timescale; -1 is an empty edit.
    pub media_time: i64,
    pub rate_integer: i16,
    pub rate_fraction: i16,
}

#[derive(Debug, Clone, Default)]
pub struct Track {
    pub id: u32,
    pub handler: [u8; 4],
    pub enabled: bool,
    pub width: u32,
    pub height: u32,
    /// Display rotation from the `tkhd` matrix, clockwise, in degrees
    /// (`0`, `90`, `180` or `270`).  The coded samples are unrotated.
    pub rotation: u16,
    pub timescale: u32,
    pub duration: u64,
    pub sample_entry: Option<SampleEntry>,
    /// The entries after the first of a sound track; see [`Track::entry_changes`].
    pub more_entries: Vec<SampleEntry>,
    pub stts: Vec<(u32, u32)>,
    pub ctts: Vec<(u32, i32)>,
    pub stsz: Vec<u32>,
    pub stco: Vec<u64>,
    pub stsc: Vec<(u32, u32, u32)>,
    pub stss: Vec<u32>,
    pub default_sample_size: u32,
    /// How many samples of `default_sample_size` the file says and has room for.
    /// Raw audio has one for each point in time, and `stsz` has no more than ten
    /// million of them.
    pub constant_samples: u64,
    /// Edit list (`edts`/`elst`) in file order; empty when the track has none.
    pub edit_list: Vec<Edit>,
    /// Decode time of the first sample. Only a file that is a piece of a
    /// longer fragmented one starts later than at 0.
    pub start: u64,
    /// Samples that the tables had at their end but the file does not have.
    pub missing: usize,
}

impl Track {
    pub fn handler_name(&self) -> String {
        fourcc(&self.handler)
    }

    pub fn sample_count(&self) -> usize {
        self.stsz.len()
    }

    pub fn duration_seconds(&self) -> f64 {
        if self.timescale == 0 {
            0.0
        } else {
            self.duration as f64 / self.timescale as f64
        }
    }

    pub fn sum_stts(&self) -> u64 {
        self.stts
            .iter()
            .map(|(count, delta)| *count as u64 * *delta as u64)
            .fold(0, u64::saturating_add)
    }

    /// Composition offset of the first sample, in track timescale units.
    ///
    /// AAC encoders put their priming samples in the first frames and
    /// declare them with a positive `ctts` offset, so a player starts
    /// presenting at this timestamp rather than at zero.  FFmpeg does the
    /// same, which is why the decoded length is `sum_stts - first_pts`
    /// rather than `sum_stts`.
    pub fn first_pts(&self) -> u64 {
        self.ctts
            .first()
            .map(|&(count, offset)| if count > 0 { offset as u64 } else { 0 })
            .unwrap_or(0)
    }

    /// Samples the track should present, in track timescale units.
    ///
    /// This is the declared track duration clipped to what the sample
    /// table actually holds, so a truncated or over-long `stts` cannot
    /// make a caller run off the end or stop short.
    pub fn presented_duration(&self) -> u64 {
        let held = self.sum_stts();
        let start = self.first_pts().min(held);
        let declared = if self.duration > 0 {
            self.duration.min(held)
        } else {
            held
        };
        declared.saturating_sub(start)
    }

    pub fn fps(&self) -> f64 {
        if self.timescale == 0 {
            return 0.0;
        }
        let ticks = self.sum_stts() as f64;
        if ticks <= 0.0 {
            return 0.0;
        }
        let frames: f64 = self.stts.iter().map(|(c, _)| *c as f64).sum();
        frames * 1e9 * 1e-9 * self.timescale as f64 / ticks
    }

    /// Drops the samples at the end that are not, or not all, in a file of
    /// `length` bytes: those of a file that was cut off. One in between stays,
    /// so that the others keep their times.
    fn drop_missing(&mut self, length: u64) {
        // `sample_table`, without the memory for it.
        let (mut sample, mut count, mut spc) = (0, 0, 0);
        let mut runs = self.stsc.iter().peekable();
        for (index, &chunk) in self.stco.iter().enumerate() {
            while let Some(run) = runs.next_if(|run| run.0 as usize <= index + 1) {
                spc = run.1 as usize;
            }
            let left = &self.stsz[sample..];
            let mut offset = chunk;
            for &size in &left[..spc.min(left.len())] {
                offset = offset.saturating_add(size.into());
                sample += 1;
                if offset <= length {
                    count = sample;
                }
            }
        }
        if count == sample {
            return;
        }
        self.missing = self.stsz.len() - count;
        self.stsz.truncate(count);
        cut_runs(&mut self.stts, count);
        cut_runs(&mut self.ctts, count);
        // The numbers start at 1.
        self.stss.retain(|&number| number as usize <= count);
    }

    /// Sizes that no file of `length` bytes can have become 0, so that nobody
    /// reserves the memory for such a sample.
    fn limit_sizes(&mut self, length: u64) {
        for size in &mut self.stsz {
            if u64::from(*size) > length {
                *size = 0;
            }
        }
    }

    /// From which sample on another sample entry is used, and its number: 0 is the
    /// first. Each of these samples comes only once.
    pub fn entry_changes(&self) -> Vec<(usize, usize)> {
        let mut changes = Vec::new();
        let (mut sample, mut entry) = (0usize, 1);
        let ends = self.stsc.iter().skip(1).map(|run| run.0 as usize);
        let ends = ends.chain([self.stco.len() + 1]);
        for (&(first, count, number), end) in self.stsc.iter().zip(ends) {
            let chunks = end.saturating_sub(first as usize);
            let samples = chunks.saturating_mul(count as usize);
            if samples == 0 {
                continue;
            }
            if sample >= self.stsz.len() {
                break;
            }
            if number != entry {
                changes.push((sample, (number as usize).saturating_sub(1)));
                entry = number;
            }
            sample = sample.saturating_add(samples);
        }
        changes
    }

    pub fn samples_per_chunk(&self, chunk: u32) -> u32 {
        let mut spc = 0;
        for &(first, count, _) in &self.stsc {
            if first <= chunk {
                spc = count;
            } else {
                break;
            }
        }
        spc
    }

    /// Byte offset and size for every sample, derived from stsc/stco/stsz.
    pub fn sample_table(&self) -> Vec<(u64, u32)> {
        let mut out = Vec::with_capacity(self.stsz.len());
        if self.stco.is_empty() || self.stsc.is_empty() {
            return out;
        }
        let mut sample = 0usize;
        let mut runs = self.stsc.iter().peekable();
        let mut spc = 0;
        for (idx, &chunk_off) in self.stco.iter().enumerate() {
            while let Some(&&(first, count, _)) = runs.peek() {
                if first as usize > idx + 1 {
                    break;
                }
                spc = count;
                runs.next();
            }
            let mut off = chunk_off;
            for _ in 0..spc {
                if sample >= self.stsz.len() {
                    return out;
                }
                let size = self.stsz[sample];
                out.push((off, size));
                off = off.saturating_add(size as u64);
                sample += 1;
            }
        }
        out
    }

    pub fn is_sync(&self, sample_index: u32) -> bool {
        if self.stss.is_empty() {
            return true;
        }
        self.stss.binary_search(&(sample_index + 1)).is_ok()
    }
}

#[derive(Debug, Clone, Default)]
pub struct Movie {
    pub path: String,
    pub file_size: u64,
    pub major_brand: String,
    pub compatible_brands: Vec<String>,
    pub top_level: Vec<(String, u64, u64)>,
    pub timescale: u32,
    pub duration: u64,
    pub tracks: Vec<Track>,
    pub moov_offset: u64,
    pub moov_size: u64,
    pub mdat_ranges: Vec<(u64, u64)>,
}

impl Movie {
    pub fn video_track(&self) -> Option<&Track> {
        self.tracks
            .iter()
            .find(|t| &t.handler == b"vide")
            .or_else(|| self.tracks.first())
    }

    pub fn audio_track(&self) -> Option<&Track> {
        self.tracks.iter().find(|t| &t.handler == b"soun")
    }

    pub fn duration_seconds(&self) -> f64 {
        if self.timescale == 0 {
            0.0
        } else {
            self.duration as f64 / self.timescale as f64
        }
    }
}

/// Cuts a table of runs off after `count` samples.
fn cut_runs<T>(runs: &mut Vec<(u32, T)>, mut count: usize) {
    runs.retain_mut(|(run, _)| {
        *run = (*run).min(u32::try_from(count).unwrap_or(u32::MAX));
        count -= *run as usize;
        *run > 0
    });
}

/// A random-access source of bytes, so the same box walker serves both a
/// file on disk (streaming, flat memory for multi-gigabyte video) and a
/// buffer already in memory (which is what audio callers have).
trait Source {
    fn size(&self) -> u64;
    fn read_range(&mut self, offset: u64, len: usize) -> Result<Vec<u8>>;
}

impl Source for &mut File {
    fn size(&self) -> u64 {
        self.metadata().map(|m| m.len()).unwrap_or(0)
    }

    fn read_range(&mut self, offset: u64, len: usize) -> Result<Vec<u8>> {
        read_at(self, offset, len)
    }
}

impl Source for &[u8] {
    fn size(&self) -> u64 {
        self.len() as u64
    }

    fn read_range(&mut self, offset: u64, len: usize) -> Result<Vec<u8>> {
        let start = offset as usize;
        let end = start.checked_add(len).unwrap_or(usize::MAX);
        self.get(start..end)
            .map(|slice| slice.to_vec())
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "range past end"))
    }
}

pub fn open(path: &str) -> Result<Movie> {
    let mut file = File::open(path)?;
    walk(&mut file, path.to_string())
}

/// Parse a file that is open already. The name in the result is empty.
pub fn open_file(file: &mut File) -> Result<Movie> {
    walk(file, String::new())
}

/// Parse whatever can be read and sought in.
pub fn read(source: &mut (impl Read + Seek)) -> Result<Movie> {
    let size = source.seek(SeekFrom::End(0))?;
    walk(Stream { source, size }, String::new())
}

struct Stream<'a, T> {
    source: &'a mut T,
    size: u64,
}

impl<T: Read + Seek> Source for Stream<'_, T> {
    fn size(&self) -> u64 {
        self.size
    }

    fn read_range(&mut self, offset: u64, len: usize) -> Result<Vec<u8>> {
        if offset.saturating_add(len as u64) > self.size {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        self.source.seek(SeekFrom::Start(offset))?;
        let mut buf = vec![0; len];
        self.source.read_exact(&mut buf)?;
        Ok(buf)
    }
}

/// Parse a complete MP4 file that is already in memory.
pub fn parse(data: &[u8]) -> Result<Movie> {
    walk(data, String::new())
}

fn walk<S: Source>(mut src: S, path: String) -> Result<Movie> {
    let file_size = src.size();
    let mut movie = Movie {
        path,
        file_size,
        ..Default::default()
    };

    let mut room = ConstantSizes {
        file_size,
        left: 10_000_000,
    };
    let mut fragments = None;
    let (mut media, mut items) = (false, false);
    let mut pos = 0u64;
    while pos.checked_add(8).is_some_and(|end| end <= file_size) {
        let header = src.read_range(pos, 8)?;
        let mut size = u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as u64;
        let typ = [header[4], header[5], header[6], header[7]];
        let mut header_len = 8u64;
        if size == 1 {
            let ext = src.read_range(pos + 8, 8)?;
            size = u64::from_be_bytes([
                ext[0], ext[1], ext[2], ext[3], ext[4], ext[5], ext[6], ext[7],
            ]);
            header_len = 16;
        } else if size == 0 {
            size = file_size - pos;
        }
        if &typ == b"uuid" {
            header_len += 16;
        }
        if size < header_len {
            break;
        }
        let len = usize::try_from(size - header_len);
        let len = len.map_err(|_| bytes::err("box larger than the address space"));
        media |= matches!(&typ, b"mdat" | b"moof");
        items |= &typ == b"meta";
        if movie.top_level.len() < MAX_LISTED {
            movie.top_level.push((fourcc(&typ), pos, size));
        }
        if &typ == b"ftyp" && size >= 16 {
            let data = src.read_range(pos + header_len, len?)?;
            let mut b = Buf::new(&data);
            movie.major_brand = fourcc(&b.fourcc()?);
            b.u32()?;
            while b.remaining() >= 4 && movie.compatible_brands.len() < MAX_BRANDS {
                movie.compatible_brands.push(fourcc(&b.fourcc()?));
            }
        } else if &typ == b"moov" && movie.moov_size == 0 {
            // ISO/IEC 14496-12, 8.2.1: a file has exactly one.
            movie.moov_offset = pos;
            movie.moov_size = size;
            if size > file_size - pos {
                return Err(bytes::err("the file ends in its movie header (moov)"));
            }
            let data = src.read_range(pos + header_len, len?)?;
            let inflated = inflate_moov(&data)?;
            let data = inflated.as_deref().unwrap_or(&data);
            parse_moov(data, &mut movie, &mut room);
            fragments = Some(Fragments::new(data, &movie));
        } else if &typ == b"moof" {
            // A cut off one is the last, and the rest of it is not there either.
            let whole = size <= (file_size - pos).min(MAX_MOOF);
            if let (Some(fragments), true) = (&mut fragments, whole) {
                let data = src.read_range(pos + header_len, len?)?;
                fragments.add(&data, pos, &mut movie, &mut room);
            }
        } else if &typ == b"mdat" && movie.mdat_ranges.len() < MAX_LISTED {
            movie.mdat_ranges.push((pos + header_len, size - header_len));
        }
        pos = pos.saturating_add(size);
    }
    // Files of still images have media and no movie.
    if movie.moov_size == 0 && media && !items {
        return Err(bytes::err(
            "the file has no movie header (moov): it was cut off or never finished",
        ));
    }
    if let Some(fragments) = fragments {
        fragments.finish(&mut movie);
    }
    for track in &mut movie.tracks {
        track.drop_missing(file_size);
        track.limit_sizes(file_size);
    }
    Ok(movie)
}

fn edit_list(trak: &[u8]) -> Vec<Edit> {
    let mut edits = Vec::new();
    let elst = find_child(trak, "edts").and_then(|edts| find_child(edts, "elst"));
    let mut b = Buf::new(elst.unwrap_or_default());
    let Ok((version, _)) = b.full_box() else {
        return edits;
    };
    let count = b.u32().unwrap_or(0);
    let size = if version == 1 { 20 } else { 12 };
    for _ in 0..count.min(b.remaining() as u32 / size) {
        let (segment_duration, media_time) = if version == 1 {
            (b.u64().unwrap_or(0), b.u64().unwrap_or(0) as i64)
        } else {
            (b.u32().unwrap_or(0) as u64, b.u32().unwrap_or(0) as i32 as i64)
        };
        edits.push(Edit {
            segment_duration,
            media_time,
            rate_integer: b.u16().unwrap_or(0) as i16,
            rate_fraction: b.u16().unwrap_or(0) as i16,
        });
    }
    edits
}

/// The most tracks of a file; the rest are left out.
const MAX_TRACKS: usize = 1000;
/// The most boxes of a file that [`Movie::top_level`] and `mdat_ranges` list,
/// and the most brands.
const MAX_LISTED: usize = 1_000_000;
const MAX_BRANDS: usize = 1000;
/// The largest header of a fragment, which has the entries of a few seconds, and
/// the largest movie header that comes out of a compressed one.
const MAX_MOOF: u64 = 64 << 20;
const MAX_INFLATED: usize = 64 << 20;

/// What the samples of tables with one size for all may take. Other tables have
/// entries in the file; these are only a number, which can be anything, in any
/// number of tracks. There is one of these to a file.
struct ConstantSizes {
    file_size: u64,
    /// Samples that all tracks together may still have.
    left: usize,
}

impl ConstantSizes {
    /// How many of `count` samples of `size` bytes to believe in.
    fn take(&mut self, count: u32, size: u32) -> usize {
        let fit = self.file_size / u64::from(size.max(1));
        let count = self.left.min(count as usize).min(usize::try_from(fit).unwrap_or(usize::MAX));
        self.left -= count;
        count
    }
}

/// QuickTime can compress the movie header: then it only has a `cmov` with the
/// method in `dcom`, and in `cmvd` the size and the data of the real one.
fn inflate_moov(data: &[u8]) -> Result<Option<Vec<u8>>> {
    let Some(cmov) = find_child(data, "cmov") else {
        return Ok(None);
    };
    let method = find_child(cmov, "dcom").and_then(|dcom| dcom.get(..4));
    if method != Some(b"zlib") {
        return Err(bytes::err("unsupported: a movie header that is not compressed with zlib"));
    }
    let cmvd = find_child(cmov, "cmvd").unwrap_or_default();
    let mut b = Buf::new(cmvd);
    let size = b.u32()? as usize;
    if size > MAX_INFLATED {
        return Err(bytes::err("unsupported: a compressed movie header of over 64 MB"));
    }
    let (movie, _) = oc_inflate::zlib(b.rest(), size).map_err(|failed| bytes::err(failed.reason))?;
    match find_child(&movie, "moov") {
        Some(moov) => Ok(Some(moov.to_vec())),
        None => Err(bytes::err("the compressed movie header has no movie in it")),
    }
}

fn parse_moov(data: &[u8], movie: &mut Movie, room: &mut ConstantSizes) {
    if let Some(mvhd) = find_child(data, "mvhd") {
        let mut b = Buf::new(mvhd);
        if let Ok((version, _)) = b.full_box() {
            if version == 1 {
                let _ = b.u64();
                let _ = b.u64();
                movie.timescale = b.u32().unwrap_or(0);
                movie.duration = b.u64().unwrap_or(0);
            } else {
                let _ = b.u32();
                let _ = b.u32();
                movie.timescale = b.u32().unwrap_or(0);
                movie.duration = b.u32().unwrap_or(0) as u64;
            }
        }
    }
    for trak in find_children(data, "trak").into_iter().take(MAX_TRACKS) {
        if let Some(track) = parse_trak(trak, room) {
            movie.tracks.push(track);
        }
    }
}

/// Clockwise display rotation in degrees from the `a`/`b` entries of a
/// `tkhd` transform matrix.  Anything that is not a right angle is
/// treated as unrotated (the player only supports right angles).
fn display_rotation(a: i32, b: i32) -> u16 {
    if a == 0 && b == 0 {
        return 0;
    }
    let degrees = (b as f64).atan2(a as f64).to_degrees();
    let rounded = ((degrees.round() as i32) % 360 + 360) % 360;
    match rounded {
        90 => 90,
        180 => 180,
        270 => 270,
        _ => 0,
    }
}

fn parse_trak(data: &[u8], room: &mut ConstantSizes) -> Option<Track> {
    let mut track = Track::default();
    if let Some(tkhd) = find_child(data, "tkhd") {
        let mut b = Buf::new(tkhd);
        if let Ok((version, flags)) = b.full_box() {
            track.enabled = (flags & 1) != 0;
            if version == 1 {
                let _ = b.u64();
                let _ = b.u64();
                track.id = b.u32().unwrap_or(0);
                let _ = b.skip(4); // reserved
                let _ = b.skip(8); // duration
            } else {
                let _ = b.u32();
                let _ = b.u32();
                track.id = b.u32().unwrap_or(0);
                let _ = b.skip(4); // reserved
                let _ = b.skip(4); // duration
            }
            let _ = b.skip(8); // reserved
            let _ = b.skip(8); // layer, alternate group, volume, reserved
            // Matrix rows: [a b u; c d v; x y w] in 16.16 fixed point.
            // atan2(b, a) is the clockwise display rotation.
            let a = b.u32().unwrap_or(0) as i32;
            let bb = b.u32().unwrap_or(0) as i32;
            let _ = b.skip(28); // u, c, d, v, x, y, w
            track.width = b.u32().unwrap_or(0) >> 16;
            track.height = b.u32().unwrap_or(0) >> 16;
            track.rotation = display_rotation(a, bb);
        }
    }
    let mdia = find_child(data, "mdia")?;
    if let Some(mdhd) = find_child(mdia, "mdhd") {
        let mut b = Buf::new(mdhd);
        if let Ok((version, _)) = b.full_box() {
            if version == 1 {
                let _ = b.u64();
                let _ = b.u64();
                track.timescale = b.u32().unwrap_or(0);
                track.duration = b.u64().unwrap_or(0);
            } else {
                let _ = b.u32();
                let _ = b.u32();
                track.timescale = b.u32().unwrap_or(0);
                track.duration = b.u32().unwrap_or(0) as u64;
            }
        }
    }
    if let Some(hdlr) = find_child(mdia, "hdlr") {
        if hdlr.len() >= 12 {
            track.handler = [hdlr[8], hdlr[9], hdlr[10], hdlr[11]];
        }
    }
    let minf = find_child(mdia, "minf")?;
    let stbl = find_child(minf, "stbl")?;
    if let Some(stsd) = find_child(stbl, "stsd") {
        let mut b = Buf::new(stsd);
        let _ = b.full_box();
        let _ = b.u32();
        if b.remaining() > 8 {
            let first = b.rest();
            let entry_len = u32::from_be_bytes([first[0], first[1], first[2], first[3]]) as usize;
            let body = if entry_len >= 8 && entry_len <= first.len() {
                &first[4..entry_len]
            } else {
                &first[4..]
            };
            let entry = match &track.handler {
                b"soun" => SampleEntry::parse_sound(body),
                _ => SampleEntry::parse(body),
            };
            if let Ok(entry) = entry {
                if entry.width != 0 {
                    track.width = entry.width as u32;
                }
                if entry.height != 0 {
                    track.height = entry.height as u32;
                }
                track.sample_entry = Some(entry);
            }
            if &track.handler == b"soun" {
                let others = bytes::child_boxes(first).into_iter().skip(1);
                track.more_entries = others
                    .filter_map(|(name, body)| {
                        SampleEntry::parse_sound(&[&name[..], body].concat()).ok()
                    })
                    .collect();
            }
        }
    }
    if let Some(stts) = find_child(stbl, "stts") {
        let mut b = Buf::new(stts);
        let _ = b.full_box();
        let count = b.u32().unwrap_or(0);
        for _ in 0..count.min(b.remaining() as u32 / 8) {
            let n = b.u32().unwrap_or(0);
            let d = b.u32().unwrap_or(0);
            track.stts.push((n, d));
        }
    }
    if let Some(ctts) = find_child(stbl, "ctts") {
        let mut b = Buf::new(ctts);
        if let Ok((version, _)) = b.full_box() {
            let count = b.u32().unwrap_or(0);
            for _ in 0..count.min(b.remaining() as u32 / 8) {
                let n = b.u32().unwrap_or(0);
                let d = b.u32().unwrap_or(0);
                track.ctts.push((n, if version == 1 { d as i32 } else { d as i32 }));
            }
        }
    }
    if let Some(stsz) = find_child(stbl, "stsz") {
        let mut b = Buf::new(stsz);
        let _ = b.full_box();
        let default_size = b.u32().unwrap_or(0);
        let count = b.u32().unwrap_or(0);
        track.default_sample_size = default_size;
        if default_size == 0 {
            for _ in 0..count.min(b.remaining() as u32 / 4) {
                track.stsz.push(b.u32().unwrap_or(0));
            }
        } else {
            // Raw audio has one sample for each point in time. Longer tables
            // of it take more memory than anyone wants to spend.
            track.constant_samples = u64::from(count).min(room.file_size / u64::from(default_size));
            track.stsz.resize(room.take(count, default_size), default_size);
        }
    }
    if let Some(stz2) = find_child(stbl, "stz2") {
        let mut b = Buf::new(stz2);
        let _ = b.full_box();
        let _ = b.u24();
        let field_size = b.u8().unwrap_or(4);
        let count = b.u32().unwrap_or(0) as usize;
        let bytes = b.rest();
        let sizes: Vec<u32> = match field_size {
            // Two to a byte, the first one in the high bits.
            4 => bytes.iter().flat_map(|&v| [u32::from(v >> 4), u32::from(v & 15)]).collect(),
            8 => bytes.iter().map(|&v| u32::from(v)).collect(),
            16 => bytes
                .chunks_exact(2)
                .map(|v| u32::from(u16::from_be_bytes([v[0], v[1]])))
                .collect(),
            _ => Vec::new(),
        };
        track.stsz.extend(sizes.into_iter().take(count));
    }
    if let Some(stco) = find_child(stbl, "stco") {
        let mut b = Buf::new(stco);
        let _ = b.full_box();
        let count = b.u32().unwrap_or(0);
        for _ in 0..count.min(b.remaining() as u32 / 4) {
            track.stco.push(b.u32().unwrap_or(0) as u64);
        }
    }
    if let Some(co64) = find_child(stbl, "co64") {
        let mut b = Buf::new(co64);
        let _ = b.full_box();
        let count = b.u32().unwrap_or(0);
        for _ in 0..count.min(b.remaining() as u32 / 8) {
            track.stco.push(b.u64().unwrap_or(0));
        }
    }
    if let Some(stsc) = find_child(stbl, "stsc") {
        let mut b = Buf::new(stsc);
        let _ = b.full_box();
        let count = b.u32().unwrap_or(0);
        for _ in 0..count.min(b.remaining() as u32 / 12) {
            let first = b.u32().unwrap_or(1);
            let spc = b.u32().unwrap_or(0);
            let desc = b.u32().unwrap_or(1);
            track.stsc.push((first, spc, desc));
        }
    }
    if let Some(stss) = find_child(stbl, "stss") {
        let mut b = Buf::new(stss);
        let _ = b.full_box();
        let count = b.u32().unwrap_or(0);
        for _ in 0..count.min(b.remaining() as u32 / 4) {
            track.stss.push(b.u32().unwrap_or(0));
        }
    }
    track.edit_list = edit_list(data);
    Some(track)
}

/// Reads `len` bytes. Fewer are an error, for which no memory is reserved.
pub fn read_at(file: &mut File, offset: u64, len: usize) -> Result<Vec<u8>> {
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = Vec::new();
    if len <= 1 << 20 || offset.saturating_add(len as u64) <= file.metadata()?.len() {
        buf.reserve_exact(len);
    }
    file.take(len as u64).read_to_end(&mut buf)?;
    if buf.len() < len {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(buf)
}

/// Returns the NAL units of a sample for the given sample entry.
pub fn sample_nals(data: &[u8], entry: &SampleEntry) -> Vec<Vec<u8>> {
    if let Some(hvcc) = &entry.hvc_c {
        return oc_bitstream::nal::split_length_prefixed(data, hvcc.length_size())
            .into_iter()
            .map(|n| n.to_vec())
            .collect();
    }
    if entry.avc_c.is_some() {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos + 4 <= data.len() {
            let len =
                u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
            pos += 4;
            if pos + len > data.len() {
                break;
            }
            out.push(data[pos..pos + len].to_vec());
            pos += len;
        }
        return out;
    }
    oc_bitstream::nal::split_annex_b(data)
        .into_iter()
        .map(|n| n.to_vec())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::display_rotation;

    #[test]
    fn changes_of_the_sample_entry_are_as_many_as_samples_at_most() {
        let track = |stsc: &[(u32, u32, u32)], chunks: usize, samples: usize| crate::Track {
            stsc: stsc.to_vec(),
            stco: vec![0; chunks],
            stsz: vec![1; samples],
            ..crate::Track::default()
        };
        // Two samples in each of chunks 1 to 3, then one.
        let runs = [(1, 2, 1), (4, 1, 2), (6, 1, 1)];
        assert_eq!(track(&runs, 7, 10).entry_changes(), [(6, 1), (8, 0)]);
        assert_eq!(track(&runs, 7, 7).entry_changes(), [(6, 1)]);
        assert_eq!(track(&[(1, 1, 3)], 2, 2).entry_changes(), [(0, 2)]);
        // Runs of the same chunk, of no samples, and behind the last.
        let same: Vec<_> = (0..1000).map(|n| (1, 1, n % 2 + 1)).collect();
        assert!(track(&same, 1, 1).entry_changes().len() <= 1);
        let none: Vec<_> = (0..1000).map(|n| (n + 1, 0, n % 2 + 1)).collect();
        assert_eq!(track(&none, 1000, 9).entry_changes(), []);
        let many: Vec<_> = (0..1000).map(|n| (n + 1, 1, n % 2 + 1)).collect();
        assert_eq!(track(&many, 1000, 9).entry_changes().len(), 8);
    }

    #[test]
    fn tkhd_matrix_rotation_right_angles() {
        assert_eq!(display_rotation(0x0001_0000, 0), 0);
        assert_eq!(display_rotation(0x0001_0000, 0x0001_0000), 0);
        assert_eq!(display_rotation(0, 0x0001_0000), 90);
        assert_eq!(display_rotation(-0x0001_0000, 0), 180);
        assert_eq!(display_rotation(0, -0x0001_0000), 270);
        assert_eq!(display_rotation(0, 0), 0);
    }
}
