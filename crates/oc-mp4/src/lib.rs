//! Minimal dependency-free ISO BMFF (MP4) demuxer tuned for HEVC video tracks.
//!
//! Only the box headers and the moov box are parsed up front, then individual
//! samples are read on demand, which keeps memory flat for multi-gigabyte files.

pub mod bytes;
pub mod hvcc;
pub mod mux;

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};

use bytes::{find_child, find_children, fourcc, Buf};
use hvcc::SampleEntry;

pub type Result<T> = io::Result<T>;

#[derive(Debug, Clone, Default)]
pub struct Track {
    pub id: u32,
    pub handler: [u8; 4],
    pub enabled: bool,
    pub width: u32,
    pub height: u32,
    pub timescale: u32,
    pub duration: u64,
    pub sample_entry: Option<SampleEntry>,
    pub stts: Vec<(u32, u32)>,
    pub ctts: Vec<(u32, i32)>,
    pub stsz: Vec<u32>,
    pub stco: Vec<u64>,
    pub stsc: Vec<(u32, u32, u32)>,
    pub stss: Vec<u32>,
    pub default_sample_size: u32,
    /// The part of the track to present, from its edit list.
    pub edit: Option<Edit>,
}

/// The one edit of an edit list that is not a pause.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Edit {
    /// Where the part starts, in track timescale units.
    pub start: u64,
    /// How long it is, in *movie* timescale units; 0 when not given.
    pub duration: u64,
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
        for (idx, &chunk_off) in self.stco.iter().enumerate() {
            let spc = self.samples_per_chunk(idx as u32 + 1);
            let mut off = chunk_off;
            for _ in 0..spc {
                if sample >= self.stsz.len() {
                    return out;
                }
                let size = self.stsz[sample];
                out.push((off, size));
                off += size as u64;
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

/// A random-access source of bytes, so the same box walker serves both a
/// file on disk (streaming, flat memory for multi-gigabyte video) and a
/// buffer already in memory (which is what audio callers have).
trait Source {
    fn size(&self) -> u64;
    fn read_range(&mut self, offset: u64, len: usize) -> Result<Vec<u8>>;
}

impl Source for File {
    fn size(&self) -> u64 {
        self.metadata().map(|m| m.len()).unwrap_or(0)
    }

    fn read_range(&mut self, offset: u64, len: usize) -> Result<Vec<u8>> {
        self.seek(SeekFrom::Start(offset))?;
        let mut data = vec![0u8; len];
        self.read_exact(&mut data)?;
        Ok(data)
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
    let file = File::open(path)?;
    walk(file, path.to_string())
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

    let mut pos = 0u64;
    while pos + 8 <= file_size {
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
        movie.top_level.push((fourcc(&typ), pos, size));
        if &typ == b"ftyp" && size >= 16 {
            let data = src.read_range(pos + header_len, (size - header_len) as usize)?;
            let mut b = Buf::new(&data);
            movie.major_brand = fourcc(&b.fourcc()?);
            b.u32()?;
            while b.remaining() >= 4 {
                movie.compatible_brands.push(fourcc(&b.fourcc()?));
            }
        } else if &typ == b"moov" {
            movie.moov_offset = pos;
            movie.moov_size = size;
            let data = src.read_range(pos + header_len, (size - header_len) as usize)?;
            parse_moov(&data, file_size, &mut movie);
        } else if &typ == b"mdat" {
            movie.mdat_ranges.push((pos + header_len, size - header_len));
        }
        pos += size;
    }
    Ok(movie)
}

fn parse_moov(data: &[u8], file_size: u64, movie: &mut Movie) {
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
    for trak in find_children(data, "trak") {
        if let Some(track) = parse_trak(trak, file_size) {
            movie.tracks.push(track);
        }
    }
}

/// How many entries of `size` bytes the rest of a table has, whatever count it
/// starts with.
fn entries(b: &Buf, size: usize) -> u32 {
    u32::try_from(b.remaining() / size).unwrap_or(u32::MAX)
}

fn parse_trak(data: &[u8], file_size: u64) -> Option<Track> {
    let mut track = Track::default();
    if let Some(tkhd) = find_child(data, "tkhd") {
        let mut b = Buf::new(tkhd);
        if let Ok((version, flags)) = b.full_box() {
            track.enabled = (flags & 1) != 0;
            if version == 1 {
                let _ = b.u64();
                let _ = b.u64();
                track.id = b.u32().unwrap_or(0);
            } else {
                let _ = b.u32();
                let _ = b.u32();
                track.id = b.u32().unwrap_or(0);
            }
            let _ = b.skip(4);
            let _ = b.skip(8);
            let _ = b.skip(6);
            let _ = b.skip(2);
            let _ = b.skip(2);
            let _ = b.skip(2);
            let _ = b.skip(36);
            track.width = b.u32().unwrap_or(0) >> 16;
            track.height = b.u32().unwrap_or(0) >> 16;
        }
    }
    track.edit = find_child(data, "edts")
        .and_then(|edts| find_child(edts, "elst"))
        .and_then(parse_elst);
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
            if let Ok(entry) = SampleEntry::parse(body) {
                if entry.width != 0 {
                    track.width = entry.width as u32;
                }
                if entry.height != 0 {
                    track.height = entry.height as u32;
                }
                track.sample_entry = Some(entry);
            }
        }
    }
    if let Some(stts) = find_child(stbl, "stts") {
        let mut b = Buf::new(stts);
        let _ = b.full_box();
        let count = b.u32().unwrap_or(0);
        for _ in 0..count.min(entries(&b, 8)) {
            let n = b.u32().unwrap_or(0);
            let d = b.u32().unwrap_or(0);
            track.stts.push((n, d));
        }
    }
    if let Some(ctts) = find_child(stbl, "ctts") {
        let mut b = Buf::new(ctts);
        if let Ok((version, _)) = b.full_box() {
            let count = b.u32().unwrap_or(0);
            for _ in 0..count.min(entries(&b, 8)) {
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
            for _ in 0..count.min(entries(&b, 4)) {
                track.stsz.push(b.u32().unwrap_or(0));
            }
        } else {
            // There is no entry per sample to go by, only that a file does not
            // have more samples than bytes.
            let room = u32::try_from(file_size).unwrap_or(u32::MAX);
            for _ in 0..count.min(room) {
                track.stsz.push(default_size);
            }
        }
    }
    if let Some(stz2) = find_child(stbl, "stz2") {
        let mut b = Buf::new(stz2);
        let _ = b.full_box();
        let _ = b.u24();
        let field_size = b.u8().unwrap_or(4);
        let count = b.u32().unwrap_or(0);
        for _ in 0..count.min(entries(&b, 1).saturating_mul(2)) {
            let v = match field_size {
                4 => {
                    let byte = b.u8().unwrap_or(0);
                    (byte >> 4) as u32
                }
                8 => b.u8().unwrap_or(0) as u32,
                16 => b.u16().unwrap_or(0) as u32,
                _ => 0,
            };
            track.stsz.push(v);
        }
    }
    if let Some(stco) = find_child(stbl, "stco") {
        let mut b = Buf::new(stco);
        let _ = b.full_box();
        let count = b.u32().unwrap_or(0);
        for _ in 0..count.min(entries(&b, 4)) {
            track.stco.push(b.u32().unwrap_or(0) as u64);
        }
    }
    if let Some(co64) = find_child(stbl, "co64") {
        let mut b = Buf::new(co64);
        let _ = b.full_box();
        let count = b.u32().unwrap_or(0);
        for _ in 0..count.min(entries(&b, 8)) {
            track.stco.push(b.u64().unwrap_or(0));
        }
    }
    if let Some(stsc) = find_child(stbl, "stsc") {
        let mut b = Buf::new(stsc);
        let _ = b.full_box();
        let count = b.u32().unwrap_or(0);
        for _ in 0..count.min(entries(&b, 12)) {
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
        for _ in 0..count.min(entries(&b, 4)) {
            track.stss.push(b.u32().unwrap_or(0));
        }
    }
    Some(track)
}

/// The only edit with media in it.  Lists that present more than one part of a
/// track are not modelled.
fn parse_elst(data: &[u8]) -> Option<Edit> {
    let mut b = Buf::new(data);
    let (version, _) = b.full_box().ok()?;
    let count = b.u32().ok()?;
    let mut found = None;
    for _ in 0..count {
        let (duration, start) = if version == 1 {
            (b.u64().ok()?, b.u64().ok()? as i64)
        } else {
            (b.u32().ok()? as u64, b.u32().ok()? as i32 as i64)
        };
        b.skip(4).ok()?;
        // A start of -1 stands for a pause.
        if let Ok(start) = u64::try_from(start) {
            if found.replace(Edit { start, duration }).is_some() {
                return None;
            }
        }
    }
    found
}

pub fn read_at(file: &mut File, offset: u64, len: usize) -> Result<Vec<u8>> {
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)?;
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
mod edit_tests {
    use super::*;

    fn elst(version: u8, edits: &[(u64, i64)]) -> Vec<u8> {
        let mut out = vec![version, 0, 0, 0];
        out.extend((edits.len() as u32).to_be_bytes());
        for &(duration, start) in edits {
            if version == 1 {
                out.extend(duration.to_be_bytes());
                out.extend(start.to_be_bytes());
            } else {
                out.extend((duration as u32).to_be_bytes());
                out.extend((start as i32).to_be_bytes());
            }
            out.extend([0, 1, 0, 0]);
        }
        out
    }

    #[test]
    fn takes_the_edit_after_a_pause_and_nothing_from_longer_lists() {
        let edit = Some(Edit { start: 1024, duration: 9000 });
        for version in [0, 1] {
            assert_eq!(parse_elst(&elst(version, &[(9000, 1024)])), edit);
            assert_eq!(parse_elst(&elst(version, &[(50, -1), (9000, 1024)])), edit);
            assert_eq!(parse_elst(&elst(version, &[(50, 0), (9000, 1024)])), None);
            assert_eq!(parse_elst(&elst(version, &[])), None);
        }
        assert_eq!(parse_elst(&[0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff]), None);
    }

    fn atom(name: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = (body.len() as u32 + 8).to_be_bytes().to_vec();
        out.extend(name);
        out.extend(body);
        out
    }

    #[test]
    fn tables_are_no_longer_than_their_boxes_and_the_file() {
        let words = |words: &[u32]| words.iter().flat_map(|w| w.to_be_bytes()).collect::<Vec<_>>();
        let huge = u32::MAX;
        let movie = |stsz: &[u32]| {
            let stbl = [
                atom(b"stts", &words(&[0, huge, 3, 1024])),
                atom(b"ctts", &words(&[0, huge])),
                atom(b"stsz", &words(stsz)),
                atom(b"stco", &words(&[0, huge, 48, 60])),
                atom(b"stsc", &words(&[0, huge, 1, huge, 1])),
                atom(b"stss", &words(&[0, huge, 1])),
            ];
            let minf = atom(b"minf", &atom(b"stbl", &stbl.concat()));
            atom(b"moov", &atom(b"trak", &atom(b"mdia", &minf)))
        };
        let file = movie(&[0, 0, huge, 10, 20]);
        let track = &parse(&file).unwrap().tracks[0];
        assert_eq!(track.stts, [(3, 1024)]);
        assert_eq!(track.stsz, [10, 20]);
        assert_eq!(track.stco, [48, 60]);
        assert_eq!(track.stsc, [(1, huge, 1)]);
        assert!(track.ctts.is_empty());
        assert_eq!(track.stss, [1]);
        let file = movie(&[0, 7, huge]);
        assert_eq!(parse(&file).unwrap().tracks[0].stsz.len(), file.len());
    }
}
