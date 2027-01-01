//! Writes MP4 files sample by sample, so that the length of a video does not
//! matter for memory: only the tables are kept until the end.

use std::fs::File;
use std::io::{self, BufWriter, Seek, SeekFrom, Write};

/// What is known of a track before its samples.
#[derive(Clone, Debug)]
pub struct TrackInfo {
    /// `vide` or `soun`.
    pub handler: [u8; 4],
    /// Ticks per second for the times of its samples.
    pub timescale: u32,
    /// The complete sample entry for `stsd`.
    pub sample_entry: Vec<u8>,
    pub width: u16,
    pub height: u16,
    /// Clockwise turn that puts the pictures upright, in degrees.
    pub rotation: u16,
}

/// Times and kind of a sample, or of several equal ones at once, as each moment of
/// uncompressed sound is a sample.
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub count: u32,
    /// Of each one.
    pub duration: u32,
    /// From decoding to presentation.
    pub offset: i32,
    /// Whether decoding can start here.
    pub sync: bool,
}

/// Which part of a track is presented, in ticks of the track (`elst`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Presented {
    /// Nanoseconds before the track begins.
    pub delay_ns: i64,
    /// Composition time of what is shown first.
    pub start: i64,
    pub duration_ns: i64,
}

struct TrackState {
    info: TrackInfo,
    presented: Option<Presented>,
    /// Offset and number of samples of each run of samples in the file.
    chunks: Vec<(u64, u32)>,
    count: u32,
    /// Runs of equal values.
    sizes: Vec<(u32, u32)>,
    durations: Vec<(u32, u32)>,
    offsets: Vec<(u32, i32)>,
    syncs: Vec<u32>,
    ticks: u64,
}

pub struct Mp4Writer {
    out: BufWriter<File>,
    position: u64,
    data_start: u64,
    tracks: Vec<TrackState>,
    last_track: Option<usize>,
}

/// Units of the movie header per second.
const MOVIE_SCALE: u64 = 90_000;

impl Mp4Writer {
    pub fn new(file: File, tracks: Vec<TrackInfo>) -> io::Result<Mp4Writer> {
        let mut writer = Mp4Writer {
            out: BufWriter::with_capacity(1 << 18, file),
            position: 0,
            data_start: 0,
            tracks: tracks
                .into_iter()
                .map(|info| TrackState {
                    info,
                    presented: None,
                    chunks: Vec::new(),
                    count: 0,
                    sizes: Vec::new(),
                    durations: Vec::new(),
                    offsets: Vec::new(),
                    syncs: Vec::new(),
                    ticks: 0,
                })
                .collect(),
            last_track: None,
        };
        // Bytes 16 and 17 of a sound entry are its version, which only QuickTime
        // files have.
        let quicktime = writer.tracks.iter().any(|track| {
            &track.info.handler == b"soun" && track.info.sample_entry.get(16..18).is_some_and(|v| v != [0, 0])
        });
        let brands: &[u8] = if quicktime { b"qt  \0\0\x02\0qt  " } else { b"isom\0\0\x02\0isomiso2mp41" };
        writer.write(&atom(b"ftyp", brands))?;
        writer.data_start = writer.position;
        // The size follows at the end; 64 bits, for files over 4 GB.
        writer.write(b"\0\0\0\x01mdat\0\0\0\0\0\0\0\0")?;
        Ok(writer)
    }

    fn write(&mut self, data: &[u8]) -> io::Result<()> {
        self.out.write_all(data)?;
        self.position += data.len() as u64;
        Ok(())
    }

    /// Adds the next sample of a track, in decoding order. The tracks should
    /// take turns about every second, which players read best.
    pub fn sample(&mut self, track: usize, sample: Sample, data: &[u8]) -> io::Result<()> {
        let at = self.position;
        self.write(data)?;
        let state = &mut self.tracks[track];
        match state.chunks.last_mut() {
            Some((_, count)) if self.last_track == Some(track) && *count < 64 => *count += sample.count,
            _ => state.chunks.push((at, sample.count)),
        }
        self.last_track = Some(track);
        state.count += sample.count;
        extend(&mut state.sizes, sample.count, data.len() as u32 / sample.count.max(1));
        extend(&mut state.durations, sample.count, sample.duration);
        extend(&mut state.offsets, sample.count, sample.offset);
        if sample.sync && sample.count == 1 {
            state.syncs.push(state.count);
        }
        state.ticks += sample.duration as u64 * sample.count as u64;
        Ok(())
    }

    /// Without this, all samples of a track are presented.
    pub fn present(&mut self, track: usize, presented: Presented) {
        self.tracks[track].presented = Some(presented);
    }

    /// Writes the tables and completes the file.
    pub fn finish(mut self) -> io::Result<()> {
        let size = self.position - self.data_start;
        self.tracks.retain(|track| !track.sizes.is_empty());
        let durations: Vec<u64> = self.tracks.iter().map(TrackState::movie_duration).collect();
        let mut movie = atom(b"mvhd", &{
            let mut b = vec![0; 12];
            put32(&mut b, MOVIE_SCALE as u32);
            put32(&mut b, durations.iter().copied().max().unwrap_or(0).min(u32::MAX as u64) as u32);
            put32(&mut b, 0x10000); // rate
            b.extend([1, 0]); // volume
            b.extend([0; 10]);
            matrix(&mut b, 0, 0, 0);
            b.extend([0; 24]);
            put32(&mut b, self.tracks.len() as u32 + 1);
            b
        });
        for (index, (track, duration)) in self.tracks.iter().zip(&durations).enumerate() {
            movie.extend(track.atom(index as u32 + 1, *duration));
        }
        self.write(&atom(b"moov", &movie))?;
        self.out.flush()?;
        let file = self.out.get_mut();
        file.seek(SeekFrom::Start(self.data_start + 8))?;
        file.write_all(&size.to_be_bytes())?;
        file.sync_all()
    }
}

fn extend<T: PartialEq>(runs: &mut Vec<(u32, T)>, more: u32, value: T) {
    match runs.last_mut() {
        Some((count, last)) if *last == value => *count += more,
        _ => runs.push((more, value)),
    }
}

fn atom(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 8);
    put32(&mut out, payload.len() as u32 + 8);
    out.extend(kind);
    out.extend(payload);
    out
}

fn put32(out: &mut Vec<u8>, value: u32) {
    out.extend(value.to_be_bytes());
}

fn put16(out: &mut Vec<u8>, value: u16) {
    out.extend(value.to_be_bytes());
}

/// The turn, and the shift that brings the picture back to the origin.
fn matrix(out: &mut Vec<u8>, rotation: u16, width: u16, height: u16) {
    const ONE: i32 = 0x10000;
    let (w, h) = ((width as i32) << 16, (height as i32) << 16);
    let [a, b, c, d, x, y] = match rotation {
        90 => [0, ONE, -ONE, 0, h, 0],
        180 => [-ONE, 0, 0, -ONE, w, h],
        270 => [0, -ONE, ONE, 0, 0, w],
        _ => [ONE, 0, 0, ONE, 0, 0],
    };
    for v in [a, b, 0, c, d, 0, x, y, 0x4000_0000] {
        put32(out, v as u32);
    }
}

fn to_movie(ns: i64) -> u64 {
    (ns.max(0) as u128 * MOVIE_SCALE as u128 / 1_000_000_000) as u64
}

impl TrackState {
    fn movie_duration(&self) -> u64 {
        match self.presented {
            Some(presented) => to_movie(presented.delay_ns) + to_movie(presented.duration_ns),
            None => self.ticks * MOVIE_SCALE / self.info.timescale.max(1) as u64,
        }
    }

    fn atom(&self, id: u32, duration: u64) -> Vec<u8> {
        let video = &self.info.handler == b"vide";
        let mut header = vec![0, 0, 0, 7]; // enabled, in the movie and its preview
        header.extend([0; 8]);
        put32(&mut header, id);
        put32(&mut header, 0);
        put32(&mut header, duration.min(u32::MAX as u64) as u32);
        header.extend([0; 12]);
        put16(&mut header, if video { 0 } else { 0x100 });
        put16(&mut header, 0);
        matrix(&mut header, self.info.rotation, self.info.width, self.info.height);
        put32(&mut header, (self.info.width as u32) << 16);
        put32(&mut header, (self.info.height as u32) << 16);
        let mut track = atom(b"tkhd", &header);

        if let Some(presented) = self.presented {
            let mut edits = Vec::new();
            if presented.delay_ns > 0 {
                edits.push((to_movie(presented.delay_ns), -1i64));
            }
            edits.push((to_movie(presented.duration_ns), presented.start.max(0)));
            let mut list = vec![1, 0, 0, 0];
            put32(&mut list, edits.len() as u32);
            for (length, start) in edits {
                list.extend(length.to_be_bytes());
                list.extend(start.to_be_bytes());
                put32(&mut list, 0x10000); // rate
            }
            track.extend(atom(b"edts", &atom(b"elst", &list)));
        }

        let mut media_header = vec![1, 0, 0, 0];
        media_header.extend([0; 16]);
        put32(&mut media_header, self.info.timescale);
        media_header.extend(self.ticks.to_be_bytes());
        put16(&mut media_header, 0x55c4); // und
        put16(&mut media_header, 0);
        let mut media = atom(b"mdhd", &media_header);
        let mut handler = vec![0; 8];
        handler.extend(self.info.handler);
        handler.extend([0; 12]);
        handler.extend(if video { &b"Video\0"[..] } else { &b"Sound\0"[..] });
        media.extend(atom(b"hdlr", &handler));
        let mut info = if video {
            atom(b"vmhd", &[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        } else {
            atom(b"smhd", &[0; 8])
        };
        info.extend(atom(b"dinf", &atom(b"dref", b"\0\0\0\0\0\0\0\x01\0\0\0\x0curl \0\0\0\x01")));
        info.extend(atom(b"stbl", &self.tables()));
        media.extend(atom(b"minf", &info));
        track.extend(atom(b"mdia", &media));
        atom(b"trak", &track)
    }

    fn tables(&self) -> Vec<u8> {
        let table = |version: u8, count: usize| {
            let mut out = vec![version, 0, 0, 0];
            put32(&mut out, count as u32);
            out
        };
        let mut entries = table(0, 1);
        entries.extend(&self.info.sample_entry);
        let mut out = atom(b"stsd", &entries);

        let mut list = table(0, self.durations.len());
        for &(count, duration) in &self.durations {
            put32(&mut list, count);
            put32(&mut list, duration);
        }
        out.extend(atom(b"stts", &list));
        if self.offsets.iter().any(|&(_, offset)| offset != 0) {
            let mut list = table(1, self.offsets.len());
            for &(count, offset) in &self.offsets {
                put32(&mut list, count);
                put32(&mut list, offset as u32);
            }
            out.extend(atom(b"ctts", &list));
        }
        if self.syncs.len() as u32 != self.count && &self.info.handler == b"vide" {
            let mut list = table(0, self.syncs.len());
            self.syncs.iter().for_each(|&sync| put32(&mut list, sync));
            out.extend(atom(b"stss", &list));
        }
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for (index, &(_, count)) in self.chunks.iter().enumerate() {
            if runs.last().map_or(true, |run| run.1 != count) {
                runs.push((index as u32 + 1, count));
            }
        }
        let mut list = table(0, runs.len());
        for (first, count) in runs {
            put32(&mut list, first);
            put32(&mut list, count);
            put32(&mut list, 1);
        }
        out.extend(atom(b"stsc", &list));
        let mut list = vec![0; 4];
        if let [(count, size @ 1..)] = self.sizes[..] {
            put32(&mut list, size);
            put32(&mut list, count);
        } else {
            put32(&mut list, 0);
            put32(&mut list, self.count);
            for &(count, size) in &self.sizes {
                (0..count).for_each(|_| put32(&mut list, size));
            }
        }
        out.extend(atom(b"stsz", &list));
        let mut list = table(0, self.chunks.len());
        let wide = self.chunks.last().is_some_and(|chunk| chunk.0 > u32::MAX as u64);
        for &(offset, _) in &self.chunks {
            if wide {
                list.extend(offset.to_be_bytes());
            } else {
                put32(&mut list, offset as u32);
            }
        }
        out.extend(atom(if wide { b"co64" } else { b"stco" }, &list));
        out
    }
}
