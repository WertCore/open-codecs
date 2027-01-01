//! Writes an edited video to a new file.
//!
//! A turned or silent video keeps its samples, and so does a shorter one if it can
//! be cut where the user wants it: before a keyframe, and after pictures that no
//! later one is needed for. What was cut away must not be in the new file, also
//! not hidden behind an edit list, as the user may have cut it for that reason.
//! Everything else is decoded, edited and coded again in the size of the source,
//! on several threads. What becomes of the sound is in [`crate::sound`]. Either way the memory that this takes does not depend on
//! the length of the video.

use std::fs::File;
use std::io;
use std::sync::mpsc;

use oc_hevc_enc::{VideoConfig, VideoEncoder};
use oc_media::{Color, Frame};
use oc_mp4::hvcc::{HvcC, SampleEntry};
use oc_mp4::{Movie, Track};
use oc_player::Player;

use crate::grade::Shape;
use crate::light::Light;
use crate::mp4_writer::{Mp4Writer, Presented, Sample, TrackInfo};
use crate::packets::{is_raw, Packets, Part};
use crate::sound::{self, Coder, Sound, SOUND_VOLUME};
use crate::trim::{self, splice, Edit, Spliced};
use crate::video_edit::{bx, hvc1_entry, sound_sample_entry, RenderConfig};

/// What the message of an error starts with when the storage is full.
pub const NO_SPACE: &str = "EXPORT_NO_SPACE";
/// And when the sound is in more parts than can be kept in order. The video can be
/// saved without it.
pub const SOUND_PARTS: &str = "EXPORT_SOUND_PARTS";

const CANCELLED: &str = "Export cancelled";
/// Tracks take turns in the file after this long.
const TURN_NS: i64 = 500_000_000;
/// A cut may be this much inside of the chosen range if that saves the quality.
const TOLERANCE_NS: i64 = 100_000_000;
/// Times of pictures that are coded again.
const TIMESCALE: u32 = 90_000;

/// And when its sound cannot be cut without something of what was cut away.
pub const SOUND_CUT: &str = "EXPORT_SOUND_CUT";

/// What an export is of, and how to follow it.
#[derive(Clone, Copy)]
struct Work<'a> {
    src: &'a str,
    progress: &'a dyn Fn(u32),
    cancelled: &'a dyn Fn() -> bool,
}

pub fn failed(what: &str) -> impl Fn(io::Error) -> String + '_ {
    move |error| match error.raw_os_error() {
        // ENOSPC and EDQUOT, the same on all systems that this runs on.
        Some(28) | Some(122) => format!("{NO_SPACE}: {error}"),
        _ => format!("{what}: {error}"),
    }
}

/// Exports `src` to `out` with the edits of `cfg`. `progress` receives 0 to 1000.
/// What was written is removed again after an error.
pub fn export_video(
    src: &str,
    out: &str,
    cfg: &RenderConfig,
    progress: &dyn Fn(u32),
    cancelled: &dyn Fn() -> bool,
) -> Result<(), String> {
    progress(0);
    // What cutting has reported stays.
    let so_far = std::cell::Cell::new(0);
    let progress = &|v: u32| {
        so_far.set(v.max(so_far.get()));
        progress(so_far.get());
    };
    let work = Work { src, progress, cancelled };
    let movie = mp4(src);
    let file_len = std::fs::metadata(src).map_or(0, |metadata| metadata.len());
    if !cfg.silent() && cfg.volume_active() && sound::can_code(src) == Some(false) {
        return Err(format!("{SOUND_VOLUME}: the sound is not decoded here"));
    }
    if !cfg.silent() && !cfg.volume_active() && too_many_parts(src, movie.as_ref()) {
        return Err(format!("{SOUND_PARTS}: more than {MAX_SAMPLES}"));
    }
    let smaller = |movie: &&Movie| {
        let track = movie.video_track();
        cfg.export_edge > 0 && track.is_some_and(|track| track.width.min(track.height) > cfg.export_edge)
    };
    let unchanged_pictures = !cfg.look_active() && !cfg.flip_h && !cfg.aspect_active();
    let copy = movie.as_ref().filter(|movie| unchanged_pictures && !smaller(movie)).and_then(|movie| CopyPlan::new(&work, movie, cfg, file_len));
    let result = match copy {
        _ if cancelled() => return Err(CANCELLED.to_string()),
        Some(plan) => {
            let checks = plan.checks.clone();
            let done = plan.run(&work, out, movie.as_ref().ok_or(CANCELLED)?, file_len, cfg);
            // Streams can do more than is thought of here.
            if done.is_ok() && !same_pictures(&work, out, &checks) && !cancelled() {
                encode(&work, out, movie.as_ref(), file_len, cfg)
            } else if cancelled() {
                Err(CANCELLED.to_string())
            } else {
                done
            }
        }
        None => encode(&work, out, movie.as_ref(), file_len, cfg),
    };
    if result.is_err() {
        let _ = std::fs::remove_file(out);
    } else {
        progress(1000);
    }
    result
}

// -------------------------------------------------------------------- Copying

#[derive(Clone)]
pub struct Source {
    pub offset: u64,
    pub size: u32,
    pub sample: Sample,
    /// Time of decoding, in ticks.
    pub at: i64,
    /// What to change in the copy.
    pub edit: Option<Box<Edit>>,
}

impl Source {
    /// Leaves out the samples of a run that begin outside of a time.
    fn crop(&mut self, from: i64, to: i64) {
        let Sample { count, duration, .. } = self.sample;
        let duration = duration.max(1) as i64;
        let up_to = |time: i64| (time.saturating_sub(self.at).saturating_add(duration - 1).max(0) / duration).min(count as i64);
        let (first, end) = (up_to(from), up_to(to));
        let size = self.size / count.max(1);
        self.sample.count = (end - first).max(0) as u32;
        self.offset = self.offset.saturating_add(first as u64 * size as u64);
        self.size = self.sample.count * size;
        self.at += first * duration;
    }

    /// Time of presentation, in ticks.
    pub fn shown(&self) -> i64 {
        self.at + self.sample.offset as i64
    }
}

/// The samples of a track.
struct Samples {
    list: Vec<Source>,
    /// Each entry is a run of samples that do not depend on each other, as in
    /// uncompressed sound.
    raw: bool,
}

/// The most samples, or runs of them, to copy: more than a day of video, in 144 MB.
const MAX_SAMPLES: usize = 3_000_000;
/// The most samples of a run, which is copied at once.
const RUN: u32 = 4096;

/// A track has more samples than [`MAX_SAMPLES`].
struct TooMany;

/// Uncompressed sound, by runs of samples that follow each other in the file, also
/// from one chunk to the next. `None` for all other tracks.
fn runs_of(track: &Track) -> Option<Result<Vec<Source>, TooMany>> {
    // One sample for each moment. The table of sizes can be shorter than it says, but
    // the chunks tell how many there are.
    let &[(total, duration @ 1)] = &track.stts[..] else { return None };
    let size = track.default_sample_size;
    let raw = track.sample_entry.as_ref().is_some_and(|entry| is_raw(entry, size));
    if &track.handler != b"soun" || !raw || !track.ctts.is_empty() {
        return None;
    }
    let mut out: Vec<Source> = Vec::new();
    let (mut at, mut left) = (0, total);
    let mut runs = track.stsc.iter().peekable();
    let mut in_chunk = 0;
    for (index, &chunk) in track.stco.iter().enumerate() {
        while let Some(&&(_, count, _)) = runs.peek().filter(|run| run.0 as usize <= index + 1) {
            in_chunk = count;
            runs.next();
        }
        let (mut offset, mut here) = (chunk, in_chunk.min(left));
        left -= here;
        while here > 0 {
            let joined = out.last_mut().filter(|last| last.offset + last.size as u64 == offset && last.sample.count < RUN);
            let count = here.min(RUN - joined.as_ref().map_or(0, |last| last.sample.count));
            if let Some(last) = joined {
                last.sample.count += count;
                last.size += size * count;
            } else if out.len() == MAX_SAMPLES {
                return Some(Err(TooMany));
            } else {
                let sample = Sample { count, duration, offset: 0, sync: true };
                out.push(Source { offset, size: size * count, sample, at, edit: None });
            }
            offset = offset.saturating_add((size * count) as u64);
            at += duration as i64 * count as i64;
            here -= count;
        }
    }
    Some(Ok(out))
}

fn samples_of(track: &Track) -> Result<Samples, TooMany> {
    if let Some(runs) = runs_of(track) {
        return Ok(Samples { list: runs?, raw: true });
    }
    if track.stsz.len() > MAX_SAMPLES {
        return Err(TooMany);
    }
    let runs = |total: usize, runs: Vec<(u32, i64)>| {
        runs.into_iter().flat_map(|(count, v)| std::iter::repeat(v).take(count as usize)).chain(std::iter::repeat(0)).take(total)
    };
    let table = track.sample_table();
    let durations = runs(table.len(), track.stts.iter().map(|&(n, v)| (n, v as i64)).collect());
    let offsets = runs(table.len(), track.ctts.iter().map(|&(n, v)| (n, v as i64)).collect());
    let mut at = 0;
    let list = table
        .into_iter()
        .zip(durations.zip(offsets))
        .enumerate()
        .map(|(index, ((offset, size), (duration, composition)))| {
            let sample = Sample {
                count: 1,
                duration: duration as u32,
                offset: composition as i32,
                sync: track.is_sync(index as u32),
            };
            at += duration;
            Source { offset, size, sample, at: at - duration, edit: None }
        })
        .collect();
    Ok(Samples { list, raw: false })
}

/// The part of a video to export.
#[derive(Clone, Copy)]
struct Range {
    start_ns: i64,
    end_ns: i64,
    /// Whether the user chose less than all of it.
    cut: bool,
}

/// The samples of a track that are in a part of the video, and when they are
/// presented.
pub struct Selection {
    samples: Vec<Source>,
    pub presented: Presented,
    timescale: u32,
    /// Start of what is presented in the source, which can be a bit after the
    /// start of the range.
    start_ns: i64,
    /// Another sample entry than in the source.
    entry: Option<Vec<u8>>,
    checks: Vec<Check>,
}

/// A time in which pictures must be those of the source, in nanoseconds.
#[derive(Clone, Copy, Debug)]
struct Check {
    in_source: i64,
    in_new: i64,
    length: i64,
}

/// What a file shows of a track, by its edit list.
struct Shown {
    /// Nanoseconds before the track begins.
    delay_ns: i64,
    /// Composition time of the start.
    first: i64,
    /// `None` up to the end of the track.
    length_ns: Option<i64>,
}

impl Shown {
    /// `None` when the track is in several parts.
    fn of(movie: &Movie, track: &Track) -> Option<Shown> {
        let ns = |edit: &oc_mp4::Edit| {
            (edit.segment_duration as i128 * 1_000_000_000 / movie.timescale.max(1) as i128) as i64
        };
        // An empty edit delays the track, and the next one says where it starts.
        let empty = track.edit_list.iter().take_while(|edit| edit.media_time < 0).map(ns).fold(0, i64::saturating_add);
        let mut parts = track.edit_list.iter().filter(|edit| edit.media_time >= 0);
        let part = parts.next();
        parts.next().is_none().then_some(Shown {
            delay_ns: empty,
            first: part.map_or(0, |edit| edit.media_time),
            length_ns: part.map(ns).filter(|&length| length > 0),
        })
    }
}

/// What a track is, for cutting it.
enum Kind<'a> {
    /// With its file.
    Video(&'a Work<'a>, &'a SampleEntry),
    /// With how far its times can be off, in ticks.
    Sound(&'a str, Packets, i64),
}

/// Whether all samples of a file are inside of it and no two share bytes. Else a
/// sample that stays can have what is in one that goes.
fn apart(mut places: Vec<(u64, u64)>, file_len: u64) -> bool {
    places.retain(|place| place.1 > 0);
    places.sort_unstable();
    let ends = places.iter().map(|&(offset, size)| offset.checked_add(size));
    let next = places.iter().skip(1).map(|place| place.0).chain([file_len]);
    ends.zip(next).all(|(end, next)| end.is_some_and(|end| end <= next))
}

fn places_apart(movie: &Movie, file_len: u64) -> bool {
    let mut places = Vec::new();
    for track in &movie.tracks {
        let Ok(samples) = samples_of(track) else { return false };
        places.extend(samples.list.iter().map(|s| (s.offset, s.size as u64)));
    }
    apart(places, file_len)
}

/// Why nothing of a track is selected.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Refused {
    /// There is nothing in the range, or the track is damaged.
    Empty,
    /// The sound cannot be cut without something of the rest.
    Uncut,
}

const EMPTY: Refused = Refused::Empty;

impl Selection {
    /// Nothing that is outside of `range` or that the source hides is selected.
    fn new(work: &Work, movie: &Movie, track: &Track, range: Range, file_len: u64) -> Result<Selection, Refused> {
        let shown = Shown::of(movie, track).ok_or(EMPTY)?;
        let entry = track.sample_entry.as_ref().ok_or(EMPTY)?;
        let kind = match &track.handler {
            b"vide" => Kind::Video(work, entry),
            _ => Kind::Sound(work.src, Packets::of(entry, track.timescale), 1),
        };
        Selection::of(samples_of(track).map_err(|_| EMPTY)?, track.timescale, kind, shown, range, file_len, &|| places_apart(movie, file_len))
    }

    fn of(
        Samples { list: mut samples, raw }: Samples,
        timescale: u32,
        kind: Kind,
        track: Shown,
        range: Range,
        file_len: u64,
        // Whether samples have nothing of each other, for all tracks.
        apart: &dyn Fn() -> bool,
    ) -> Result<Selection, Refused> {
        let ticks = |ns: i64| (ns as i128 * timescale as i128 / 1_000_000_000) as i64;
        let end_ns = match track.length_ns {
            Some(length) => range.end_ns.min(track.delay_ns.saturating_add(length)),
            None => range.end_ns,
        };
        if timescale == 0 || end_ns <= track.delay_ns.max(range.start_ns) {
            return Err(EMPTY);
        }
        let chosen = track.first.checked_add(ticks((range.start_ns - track.delay_ns).max(0))).ok_or(EMPTY)?;
        let mut from = chosen;
        let mut to = track.first.checked_add(ticks(end_ns - track.delay_ns)).ok_or(EMPTY)?;
        let whole = |s: &Source| s.offset.saturating_add(s.size as u64) <= file_len;
        let picture = samples.iter().map(|s| s.sample.duration as i64).max().unwrap_or(0);
        let mut entry = None;
        let mut exact = Vec::new();
        // Of sound that does not start with a packet.
        let mut late = 0;
        let (begin, end) = if let Kind::Video(work, own) = kind {
            if !range.cut && samples.iter().all(|s| (from..to).contains(&s.shown())) {
                (0, samples.len())
            } else if !apart() {
                return Err(EMPTY);
            } else {
                // To the picture, or with some coded once more, or a bit shorter.
                let all = |cut: &Cut| {
                    let kept = |s: &&Source| (from..to).contains(&s.shown());
                    samples.iter().filter(kept).count() == cut.end - cut.begin
                };
                let clean = clean_cut(&samples, from, to, picture.min(ticks(TOLERANCE_NS))).filter(all);
                let spliced = match clean {
                    None if plausible(&samples, file_len) => spliced(work, own, &samples, from, to),
                    _ => None,
                };
                if let Some(new) = spliced {
                    samples = new.samples;
                    entry = Some(new.entry);
                    exact = new.exact;
                    from = samples.iter().map(Source::shown).min().ok_or(EMPTY)?;
                    (0, samples.len())
                } else {
                    let cut = clean.or_else(|| clean_cut(&samples, from, to, ticks(TOLERANCE_NS))).ok_or(EMPTY)?;
                    (from, to) = (cut.from, cut.to);
                    (cut.begin, cut.end)
                }
            }
        } else if raw {
            // Exactly what is in the range.
            let end = |s: &Source| s.at + s.sample.duration as i64 * s.sample.count as i64;
            if (from > 0 || samples.last().map_or(0, end) > to) && !apart() {
                return Err(Refused::Uncut);
            }
            samples.iter_mut().for_each(|s| s.crop(from, to));
            samples.retain(|s| s.sample.count > 0);
            from = from.max(samples.first().ok_or(EMPTY)?.at);
            to = to.min(samples.last().map_or(to, end));
            (0, samples.len())
        } else {
            let Kind::Sound(src, packets, slack) = kind else { return Err(EMPTY) };
            let last = samples.last().ok_or(EMPTY)?;
            let (all, packet) = (last.at + last.sample.duration as i64, samples[0].sample.duration as i64);
            // An encoder begins with some packets that are hidden, and the last one is
            // mostly longer than the sound in it. More than that was cut away.
            let clean = [
                from > 0 && (range.cut && from > track.first || from > 3 * packet),
                to < all && (range.cut || all - to > 2 * packet),
            ];
            if clean != [false; 2] && !apart() {
                return Err(Refused::Uncut);
            }
            samples = packets.choose(src, samples, Part { from, to, clean, timescale, slack }).ok_or(Refused::Uncut)?;
            if samples.is_empty() {
                return Err(EMPTY);
            }
            late = (samples.first().ok_or(EMPTY)?.at - from).max(0);
            from += late;
            (0, samples.len())
        };
        let own = |s: &&Source| !matches!(s.edit.as_deref(), Some(Edit::Made(_)));
        if begin >= end || !samples[begin..end].iter().filter(own).all(whole) {
            return Err(EMPTY);
        }
        // Samples that share their bytes would make a file of any length.
        if samples[begin..end].iter().filter(own).map(|s| s.size as u64).sum::<u64>() > file_len {
            return Err(EMPTY);
        }
        samples.truncate(end);
        samples.drain(..begin);
        let base = samples[0].at;
        samples.iter_mut().for_each(|sample| sample.at -= base);
        let ns = |ticks: i64| (ticks as i128 * 1_000_000_000 / timescale as i128) as i64;
        Ok(Selection {
            samples,
            presented: Presented {
                delay_ns: (track.delay_ns - range.start_ns).max(0) + ns(late),
                start: from - base,
                duration_ns: ns(to - from),
            },
            timescale,
            start_ns: range.start_ns + ns(from - chosen),
            entry,
            checks: checks(&exact, picture)
                .into_iter()
                .map(|(begin, end)| {
                    let begin = begin.max(from);
                    Check {
                        in_source: ns(begin - track.first) + track.delay_ns,
                        in_new: ns(begin - from) + (track.delay_ns - range.start_ns).max(0),
                        length: ns(end.min(to) - begin),
                    }
                })
                .collect(),
        })
    }

    fn time_ns(&self, index: usize) -> i64 {
        let ticks = self.samples[index].at - self.presented.start;
        (ticks as i128 * 1_000_000_000 / self.timescale as i128) as i64 + self.presented.delay_ns
    }
}

/// What the new pictures of a cut may take. A 4K picture without loss has about
/// 5 MB with 8 bits and 8 MB with 10, and cameras need one to four, so the
/// larger number is for a dozen. In between, they may be as large as all that is
/// kept, which is no larger than the file.
const SPLICE_BYTES: std::ops::RangeInclusive<usize> = 32 << 20..=96 << 20;

/// Whether samples are inside of a file and do not share bytes, which would let
/// small files take any time and space.
fn plausible(samples: &[Source], file_len: u64) -> bool {
    let inside = |s: &Source| s.offset.saturating_add(s.size as u64) <= file_len;
    samples.iter().all(inside) && samples.iter().fold(0u64, |sum, s| sum.saturating_add(s.size as u64)) <= file_len
}

fn spliced(work: &Work, entry: &SampleEntry, samples: &[Source], from: i64, to: i64) -> Option<Spliced> {
    let kept = samples.iter().filter(|s| (from..to).contains(&s.shown()));
    let kept = kept.fold(0usize, |sum, s| sum.saturating_add(s.size as usize));
    let budget = kept.clamp(*SPLICE_BYTES.start(), *SPLICE_BYTES.end());
    let file = File::open(work.src).ok()?;
    // Each picture near the cuts is read three times or so.
    let near = samples.len().min(400);
    let worked = |reads: usize| (work.progress)((reads * 300 / near).min(400) as u32);
    splice(trim::Track { file, samples, entry, from, to, budget, cancelled: work.cancelled, worked: &worked, reads: 0 })
}

/// Times around pictures that were coded once more, with a few that follow.
fn checks(exact: &[i64], picture: i64) -> Vec<(i64, i64)> {
    let mut times = exact.to_vec();
    times.sort_unstable();
    let mut out: Vec<(i64, i64)> = Vec::new();
    for time in times {
        let end = time.saturating_add(picture.saturating_mul(8));
        match out.last_mut() {
            Some(last) if last.1 >= time => last.1 = end,
            _ => out.push((time, end)),
        }
    }
    out
}

/// Whether a new file shows the same pictures as its source where it must.
fn same_pictures(work: &Work, out: &str, checks: &[Check]) -> bool {
    let pictures = |path: &str, from: i64, length: i64, threads: usize| {
        let mut player = Player::open_with_threads(path, threads).ok()?;
        player.seek(from).ok()?;
        let mut left = true;
        Some(std::iter::from_fn(move || loop {
            let frame = player.next_video_frame().ok().flatten().filter(|_| left)?;
            // Times are rounded.
            if frame.pts_ns >= from + length - 1000 {
                left = false;
                return None;
            }
            if frame.pts_ns >= from - 1000 {
                return Some(frame.frame);
            }
        }))
    };
    let threads = oc_media::default_threads().div_ceil(2).min(4);
    checks.iter().all(|check| {
        let was = pictures(work.src, check.in_source, check.length, threads);
        let is = pictures(out, check.in_new, check.length, threads);
        let (Some(mut was), Some(mut is)) = (was, is) else { return false };
        loop {
            match (was.next(), is.next()) {
                _ if (work.cancelled)() => return false,
                (Some(a), Some(b)) => {
                    let rows = |f: &Frame, c: usize| f.plane(c).map_or(0, |plane| plane.height());
                    let same = (0..3).all(|c| {
                        rows(&a, c) == rows(&b, c)
                            && (0..rows(&a, c)).all(|y| a.plane(c).map(|p| p.row(y)) == b.plane(c).map(|p| p.row(y)))
                    });
                    if !same {
                        return false;
                    }
                }
                (a, b) => return a.is_none() && b.is_none(),
            }
        }
    })
}

/// Samples `begin..end` of a video, all shown in `from..to`.
#[derive(Clone, Copy)]
struct Cut {
    begin: usize,
    end: usize,
    from: i64,
    to: i64,
}

/// The largest cut in `from..to` that needs no sample outside of it and has none
/// that is shown outside of it. `None` if it is shorter by more than `tolerance`
/// at an end.
fn clean_cut(samples: &[Source], from: i64, to: i64, tolerance: i64) -> Option<Cut> {
    let shown = Source::shown;
    let begin = samples.iter().position(|s| s.sample.sync && shown(s) >= from)?;
    let start = shown(&samples[begin]);
    if start - from > tolerance || samples[begin..].iter().any(|s| shown(s) < start) {
        return None;
    }
    // Pictures are coded in another order than they are shown. The video can end
    // where all that is coded so far is shown before all that follows.
    let mut last = i64::MIN;
    let mut latest = Vec::with_capacity(samples.len() - begin);
    for sample in &samples[begin..] {
        last = last.max(shown(sample));
        latest.push(last);
    }
    let mut next = i64::MAX;
    for index in (0..latest.len()).rev() {
        if latest[index] < to && latest[index] < next {
            let end = next.min(to);
            let fits = next != i64::MAX || begin + index + 1 == samples.len();
            return (fits && to - end <= tolerance)
                .then_some(Cut { begin, end: begin + index + 1, from: start, to: end });
        }
        next = next.min(shown(&samples[begin + index]));
    }
    None
}

/// Copies the samples of a track that come before a time.
pub struct Copier {
    file: File,
    pub selection: Selection,
    next: usize,
    pub track: usize,
}

impl Copier {
    fn new(src: &str, selection: Selection) -> Result<Copier, String> {
        let file = File::open(src).map_err(|error| format!("open source: {error}"))?;
        Ok(Copier { file, selection, next: 0, track: 0 })
    }

    pub fn until(&mut self, ns: i64, writer: &mut Mp4Writer) -> Result<(), String> {
        while self.next < self.selection.samples.len() && self.selection.time_ns(self.next) < ns {
            let source = &self.selection.samples[self.next];
            let data = match source.edit.as_deref() {
                Some(Edit::Made(data)) => data.clone(),
                edit => {
                    let data = oc_mp4::read_at(&mut self.file, source.offset, source.size as usize)
                        .map_err(|error| format!("read source: {error}"))?;
                    match edit {
                        Some(edit) => edit.apply(data)?,
                        None => data,
                    }
                }
            };
            writer.sample(self.track, source.sample, &data).map_err(failed("write export"))?;
            self.next += 1;
        }
        Ok(())
    }

    pub fn done(&self) -> bool {
        self.next == self.selection.samples.len()
    }
}

struct CopyPlan {
    checks: Vec<Check>,
    video: Selection,
    range: Range,
    track: TrackInfo,
}

/// The sound of a part of a video: copied, or coded again where it has to change or
/// MP4 has no such sound. `None` for silence.
fn sound_of(work: &Work, movie: Option<&Movie>, range: Range, file_len: u64, cfg: &RenderConfig) -> Result<Option<(Sound, TrackInfo)>, String> {
    if cfg.silent() {
        return Ok(None);
    }
    if !cfg.volume_active() {
        let copy = match movie {
            Some(movie) => audio_track(work, movie, range, file_len),
            None => matroska_audio(work.src, range, file_len),
        };
        match copy {
            Ok((selection, info)) => return Ok(Some((Sound::Copy(Copier::new(work.src, selection)?), info))),
            Err(Refused::Uncut) if sound::can_code(work.src) != Some(true) => {
                return Err(format!("{SOUND_CUT}: no rule for this sound"));
            }
            Err(_) => {}
        }
    }
    let coder = Coder::new(work.src, range.start_ns, range.end_ns, cfg.volume);
    Ok(coder.and_then(|coder| Some((coder.info()?, coder))).map(|(info, coder)| (Sound::Code(Box::new(coder)), info)))
}

fn audio_track(work: &Work, movie: &Movie, range: Range, file_len: u64) -> Result<(Selection, TrackInfo), Refused> {
    let track = movie.audio_track().ok_or(EMPTY)?;
    let sample_entry = track.sample_entry.as_ref().and_then(sound_sample_entry).ok_or(EMPTY)?;
    let info = TrackInfo {
        handler: *b"soun",
        timescale: track.timescale,
        sample_entry,
        width: 0,
        height: 0,
        rotation: 0,
    };
    Ok((Selection::new(work, movie, track, range, file_len)?, info))
}

/// Files of other kinds look like an MP4 file without tracks.
fn mp4(src: &str) -> Option<Movie> {
    oc_mp4::open(src).ok().filter(|movie| !movie.tracks.is_empty())
}

/// Whether the sound of a video cannot be copied only because of its length.
fn too_many_parts(src: &str, movie: Option<&Movie>) -> bool {
    match movie {
        Some(movie) => movie.audio_track().is_some_and(|track| samples_of(track).is_err()),
        None => {
            let open = || oc_mkv::IndexedMovie::open_file(File::open(src).ok()?).ok();
            open().is_some_and(|movie| {
                let index = movie.audio_track().and_then(|track| movie.track_index(track.number));
                index.is_some_and(|index| movie.places().iter().filter(|p| p.track == index).count() > MAX_SAMPLES)
            })
        }
    }
}

/// Whether an exported video has the sound of its source. `false` as well for a
/// video without sound.
pub fn keeps_sound(src: &str) -> bool {
    can_be_copied(src) || sound::can_code(src) == Some(true)
}

fn can_be_copied(src: &str) -> bool {
    let range = Range { start_ns: 0, end_ns: i64::MAX / 2, cut: false };
    match mp4(src) {
        Some(movie) => {
            let work = Work { src, progress: &|_| {}, cancelled: &|| false };
            audio_track(&work, &movie, range, u64::MAX).is_ok()
        }
        None => matroska_audio(src, range, u64::MAX).is_ok(),
    }
}

/// The sound of a Matroska or WebM file, for the kinds that MP4 has as well.
fn matroska_audio(src: &str, range: Range, file_len: u64) -> Result<(Selection, TrackInfo), Refused> {
    let file = File::open(src).map_err(|_| EMPTY)?;
    let movie = oc_mkv::IndexedMovie::open_file(file).map_err(|_| EMPTY)?;
    let number = movie.audio_track().ok_or(EMPTY)?.number;
    let index = movie.track_index(number).ok_or(EMPTY)?;
    let track = &movie.tracks()[index];
    let rate = Some(track.sample_rate as u32).filter(|rate| (8000..=192_000).contains(rate)).ok_or(EMPTY)?;
    let channels = track.channels as u16;
    // A copy has to have what was packed.
    if !track.encodings.is_plain() {
        return Err(EMPTY);
    }
    let private = &track.codec_private[..];
    let (sample_entry, timescale, packets) = match track.codec_id.as_str() {
        "A_AAC" => (mpeg_sound_entry(0x40, private, channels, rate), rate, Packets::aac(private, rate)),
        "A_MPEG/L3" => (mpeg_sound_entry(0x6B, &[], channels, rate), rate, Packets::Mpeg),
        // Its times are always in this unit.
        "A_OPUS" => (opus_entry(private, channels).ok_or(EMPTY)?, 48_000, Packets::opus(private.get(18..))),
        _ => return Err(EMPTY),
    };
    let ticks = |ns: i64| (ns as i128 * timescale as i128 / 1_000_000_000) as i64;
    let mut samples: Vec<Source> = movie
        .places()
        .iter()
        .filter(|place| place.track == index)
        .take(MAX_SAMPLES)
        .map(|place| Source {
            offset: place.offset,
            size: place.size as u32,
            sample: Sample { count: 1, duration: 0, offset: 0, sync: true },
            at: ticks(place.pts_ns),
            edit: None,
        })
        .collect();
    // Times are rounded to milliseconds, but packets of AAC follow each other. When
    // the first one is not at the start, all of them together say where it is.
    if let Packets::Aac(..) = packets {
        let frame = oc_aac_enc::FRAME as i64;
        let late = samples.iter().zip(0..).map(|(s, i)| s.at - i * frame);
        let (first, last) = late.fold((i64::MAX, i64::MIN), |(a, b), v| (a.min(v), b.max(v)));
        if last.saturating_sub(first) <= timescale as i64 / 400 {
            let begin = if samples.first().is_some_and(|s| s.at == 0) { 0 } else { (first + last) / 2 };
            samples.iter_mut().zip(0..).for_each(|(s, i)| s.at = begin + i * frame);
        }
    }
    // Each packet lasts until the next one, and the last as long as the one before.
    let begin = samples.first().ok_or(EMPTY)?.at;
    let mut duration = 1024;
    for i in 0..samples.len() {
        if let Some(next) = samples.get(i + 1) {
            duration = (next.at - samples[i].at).clamp(0, timescale as i64 * 3600);
        }
        samples[i].sample.duration = duration as u32;
        samples[i].at = if i == 0 { begin } else { samples[i - 1].at + samples[i - 1].sample.duration as i64 };
    }
    // Times are in milliseconds.
    let slack = timescale as i64 / 1000 + 1;
    let places = || movie.places().iter().map(|place| (place.offset, place.size as u64)).collect();
    let apart = || apart(places(), file_len);
    let shown = Shown { delay_ns: 0, first: (track.codec_delay_ns.min(1_000_000_000) as i64 * timescale as i64 + 500_000_000) / 1_000_000_000, length_ns: None };
    let info = TrackInfo { handler: *b"soun", timescale, sample_entry, width: 0, height: 0, rotation: 0 };
    Ok((Selection::of(Samples { list: samples, raw: false }, timescale, Kind::Sound(src, packets, slack), shown, range, file_len, &apart)?, info))
}

fn sound_entry(kind: &[u8; 4], channels: u16, rate: u32, configuration: &[u8]) -> Vec<u8> {
    let mut entry = vec![0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0];
    entry.extend(channels.to_be_bytes());
    entry.extend([0, 16, 0, 0, 0, 0]);
    // Rates above are only in the configuration.
    entry.extend(u16::try_from(rate).unwrap_or(0).to_be_bytes());
    entry.extend([0, 0]);
    entry.extend(configuration);
    bx(kind, &entry)
}

/// `mp4a` with the descriptors of ISO/IEC 14496-1.
pub fn mpeg_sound_entry(object_type: u8, config: &[u8], channels: u16, rate: u32) -> Vec<u8> {
    fn descriptor(tag: u8, payload: &[u8]) -> Vec<u8> {
        let size = payload.len() as u32;
        let mut out = vec![tag, 0x80 | (size >> 21) as u8, 0x80 | (size >> 14) as u8];
        out.extend([0x80 | (size >> 7) as u8, size as u8 & 0x7F]);
        out.extend(payload);
        out
    }
    let mut decoder = vec![object_type, 0x15];
    decoder.extend([0; 11]);
    if !config.is_empty() {
        decoder.extend(descriptor(5, config));
    }
    let stream = [vec![0, 0, 0], descriptor(4, &decoder), descriptor(6, &[2])].concat();
    let esds = [vec![0; 4], descriptor(3, &stream)].concat();
    sound_entry(b"mp4a", channels, rate, &bx(b"esds", &esds))
}

/// `Opus` from the header that Matroska has: the same fields, little-endian.
fn opus_entry(head: &[u8], channels: u16) -> Option<Vec<u8>> {
    let fields = head.strip_prefix(b"OpusHead")?.get(..11)?;
    let mut config = vec![0, fields[1], fields[3], fields[2], fields[7], fields[6], fields[5], fields[4]];
    config.extend([fields[9], fields[8], fields[10]]);
    // The mapping of channels follows for more than stereo.
    if fields[10] != 0 {
        config.extend(head.get(19..21 + fields[1] as usize)?);
    }
    Some(sound_entry(b"Opus", channels, 48_000, &bx(b"dOps", &config)))
}

impl CopyPlan {
    /// `None` when the samples are of a kind that cannot be copied.
    fn new(work: &Work, movie: &Movie, cfg: &RenderConfig, file_len: u64) -> Option<CopyPlan> {
        let track = movie.video_track().filter(|track| &track.handler == b"vide")?;
        let size = |v: u32| u16::try_from(v).ok();
        let entry = track.sample_entry.as_ref()?;
        let duration_ns = presented_duration_ns(movie, track);
        let (start_ns, end_ns) = cfg.trim_range(duration_ns);
        let cut = start_ns > 0 || end_ns < duration_ns;
        let mut video = Selection::new(work, movie, track, Range { start_ns, end_ns, cut }, file_len).ok()?;
        // The sound follows the pictures if those start a bit later or end earlier.
        let end_ns = video.start_ns + video.presented.delay_ns + video.presented.duration_ns;
        let range = Range { start_ns: video.start_ns, end_ns, cut };
        let track = TrackInfo {
            handler: *b"vide",
            timescale: track.timescale,
            sample_entry: video.entry.take().unwrap_or_else(|| entry.raw.clone()),
            width: size(track.width)?,
            height: size(track.height)?,
            rotation: (track.rotation + 90 * cfg.quarter_turns as u16) % 360,
        };
        Some(CopyPlan { checks: std::mem::take(&mut video.checks), video, range, track })
    }

    fn run(self, work: &Work, out: &str, movie: &Movie, file_len: u64, cfg: &RenderConfig) -> Result<(), String> {
        let mut tracks = vec![self.track];
        let mut sound = sound_of(work, Some(movie), self.range, file_len, cfg)?.map(|(sound, info)| {
            tracks.push(info);
            sound
        });
        let mut writer = File::create(out)
            .and_then(|file| Mp4Writer::new(file, tracks))
            .map_err(failed("create export"))?;
        let length = self.video.presented.duration_ns.max(1);
        writer.present(0, self.video.presented);
        let mut video = Copier::new(work.src, self.video)?;
        if let Some(sound) = &mut sound {
            sound.begin(1, &mut writer);
        }
        // Samples before the first that is shown have times below zero.
        let mut until = video.selection.time_ns(0).min(0);
        while !video.done() || sound.as_ref().is_some_and(|sound| !sound.done()) {
            if (work.cancelled)() {
                return Err(CANCELLED.to_string());
            }
            until = until.saturating_add(TURN_NS);
            video.until(until, &mut writer)?;
            if let Some(sound) = &mut sound {
                sound.until(until, &mut writer)?;
            }
            (work.progress)((until.clamp(0, length) as i128 * 990 / length as i128) as u32);
        }
        writer.finish().map_err(failed("write export"))
    }
}

fn presented_duration_ns(movie: &Movie, track: &Track) -> i64 {
    let ns = |ticks: u64, scale: u32| (ticks as i128 * 1_000_000_000 / scale.max(1) as i128) as i64;
    match movie.duration {
        0 => ns(track.presented_duration(), track.timescale),
        duration => ns(duration, movie.timescale),
    }
}

// ------------------------------------------------------------- Coding again

/// A picture on its way to the encoder.
struct Picture {
    yuv: Yuv,
    shape: Shape,
    color: Color,
    /// From the start of the export.
    at_ns: i64,
    duration_ns: i64,
}

enum Yuv {
    Eight(Vec<u8>),
    Ten(Vec<u16>),
}

/// Memory from picture to picture.
#[derive(Default)]
struct Buffers {
    eight: [Vec<u8>; 2],
    ten: [Vec<u16>; 2],
}

impl Buffers {
    /// The edited picture. `used` is one that is not needed any more.
    fn edit(&mut self, frame: &Frame, shape: &Shape, cfg: &RenderConfig, used: Option<Yuv>) -> Yuv {
        if shape.depth() == 8 {
            let mut out = if let Some(Yuv::Eight(used)) = used { used } else { Vec::new() };
            shape.apply(frame, cfg, &mut self.eight, &mut out);
            Yuv::Eight(out)
        } else {
            let mut out = if let Some(Yuv::Ten(used)) = used { used } else { Vec::new() };
            shape.apply(frame, cfg, &mut self.ten, &mut out);
            Yuv::Ten(out)
        }
    }
}

fn encode(
    work: &Work,
    out: &str,
    movie: Option<&Movie>,
    file_len: u64,
    cfg: &RenderConfig,
) -> Result<(), String> {
    let Work { src, progress, cancelled } = *work;
    let mut player = Player::open(src).map_err(|error| format!("open source: {error}"))?;
    let info = player.info().clone();
    let video = info.video.ok_or("source has no video track")?;
    let duration_ns = info.duration_ns.max(1);
    let (start_ns, end_ns) = cfg.trim_range(duration_ns);
    // The source may hide pictures after the end of its track.
    let last_ns = match movie.and_then(|movie| Some((movie, movie.video_track()?))) {
        Some((movie, track)) => {
            let shown = Shown::of(movie, track).ok_or("videos in several parts are not supported")?;
            shown.length_ns.map_or(end_ns, |length| end_ns.min(length))
        }
        None => end_ns,
    };
    if last_ns <= start_ns {
        return Err("trim range is empty".to_string());
    }
    let range = Range { start_ns, end_ns, cut: start_ns > 0 || end_ns < duration_ns };
    // Coding takes most of the time, and each thread of the decoder has pictures.
    let _ = player.set_threads(oc_media::default_threads().div_ceil(2).min(4));
    if start_ns > 0 {
        player.seek(start_ns).map_err(|error| format!("seek source: {error}"))?;
    }
    let light = light_of(src, movie).sensible();
    let peak = light.peak();
    let fps = if (1.0..=960.0).contains(&video.fps) { video.fps } else { 30.0 };
    let sound = sound_of(work, movie, range, file_len, cfg)?;

    std::thread::scope(|scope| {
        // Decoding and editing on one side, coding on the other.
        let (made, pictures) = mpsc::sync_channel::<Result<Picture, String>>(1);
        let (give_back, used) = mpsc::channel::<Yuv>();
        scope.spawn(move || {
            let mut shape: Option<Shape> = None;
            let mut buffers = Buffers::default();
            loop {
                let picture = match player.next_video_frame() {
                    Ok(Some(frame)) if frame.pts_ns < start_ns => continue,
                    Ok(Some(frame)) if frame.pts_ns < last_ns => {
                        let shape = shape.get_or_insert_with(|| Shape::new(&frame.frame, frame.rotation, cfg).no_brighter_than(peak));
                        if shape.fits(&frame.frame, frame.rotation, cfg) {
                            Ok(Picture {
                                yuv: buffers.edit(&frame.frame, shape, cfg, used.try_recv().ok()),
                                shape: shape.clone(),
                                color: shape.color(),
                                at_ns: frame.pts_ns - start_ns,
                                duration_ns: frame.duration_ns,
                            })
                        } else {
                            Err("the size or the colours of the video change".to_string())
                        }
                    }
                    Ok(_) => break,
                    Err(error) => Err(format!("decode: {error}")),
                };
                let failed = picture.is_err();
                // Nobody takes it any more after a cancellation.
                if made.send(picture).is_err() || failed {
                    break;
                }
            }
        });

        let first = match pictures.recv() {
            Ok(picture) => picture?,
            Err(_) => return Err("no video frames in the trim range".to_string()),
        };
        let (width, height, color) = (first.shape.width, first.shape.height, first.color);
        let config = VideoConfig {
            width,
            height,
            qp: 25,
            keyframe_interval: (fps * 2.0).round().max(1.0) as usize,
            fps,
            color: Some([color.primaries, color.transfer, color.matrix]),
            full_range: color.full_range,
            bit_depth: first.shape.depth() as u32,
            threads: 0,
        };
        let mut next = Some(first);
        let mut rate = Rate::new(movie, &config, (video.width * video.height) as usize);
        let mut encoder = VideoEncoder::new(config).map_err(|error| format!("encode: {error}"))?;
        let sets = encoder.parameter_sets();
        let light = light_after(light, color, cfg.look_active());
        let boxes = [vec![color_box(color)], light.boxes()].concat();
        let entry = hvc1_entry(&hvcc(&sets, light.sei())?, width as u16, height as u16, &boxes);
        let mut tracks = vec![TrackInfo {
            handler: *b"vide",
            timescale: TIMESCALE,
            sample_entry: entry,
            width: width as u16,
            height: height as u16,
            rotation: 0,
        }];
        let mut sound = sound.map(|(sound, info)| {
            tracks.push(info);
            sound
        });
        let mut writer = File::create(out)
            .and_then(|file| Mp4Writer::new(file, tracks))
            .map_err(failed("create export"))?;
        if let Some(sound) = &mut sound {
            sound.begin(1, &mut writer);
        }
        let span = end_ns - start_ns;
        let ticks = |ns: i64| ((ns as i128 * TIMESCALE as i128 + 500_000_000) / 1_000_000_000) as i64;
        // The first picture also fills the time before it.
        let mut shown = 0;
        while let Some(picture) = next.take() {
            if cancelled() {
                return Err(CANCELLED.to_string());
            }
            next = pictures.recv().ok().transpose()?;
            let end = match &next {
                Some(next) => next.at_ns,
                None if picture.duration_ns > 0 => (picture.at_ns + picture.duration_ns).min(span),
                None => span,
            };
            let duration = (ticks(end) - shown).max(1);
            let frame = match &picture.yuv {
                Yuv::Eight(yuv) => encoder.encode(yuv),
                Yuv::Ten(yuv) => encoder.encode_words(yuv),
            };
            let frame = frame.map_err(|error| format!("encode: {error}"))?;
            let at_ns = picture.at_ns;
            // Fails when there are no more pictures.
            let _ = give_back.send(picture.yuv);
            if let Some(qp) = rate.after(frame.nal.len()) {
                encoder.set_qp(qp);
            }
            let mut data = (frame.nal.len() as u32).to_be_bytes().to_vec();
            data.extend(frame.nal);
            let sample = Sample { count: 1, duration: duration as u32, offset: 0, sync: frame.keyframe };
            writer.sample(0, sample, &data).map_err(failed("write export"))?;
            shown += duration;
            // Every keyframe is a good place for the other track to catch up.
            if let Some(sound) = sound.as_mut().filter(|_| frame.keyframe || next.is_none()) {
                sound.until(if next.is_none() { i64::MAX } else { at_ns + TURN_NS }, &mut writer)?;
            }
            progress((at_ns as i128 * 990 / span as i128) as u32);
        }
        writer.finish().map_err(failed("write export"))
    })
}

/// Chooses the quality so that a file is about as large as its source, or a bit
/// larger, as coding again needs more for the same quality.
struct Rate {
    /// Bytes for a picture.
    target: f64,
    qp: i32,
    bytes: usize,
    pictures: usize,
}

impl Rate {
    fn new(movie: Option<&Movie>, config: &VideoConfig, source_area: usize) -> Rate {
        let area = (config.width * config.height) as f64;
        let of_source = movie.and_then(|movie| movie.video_track()).filter(|track| !track.stsz.is_empty()).map(|track| {
            let bytes: u64 = track.stsz.iter().map(|&size| size as u64).sum();
            bytes as f64 / track.stsz.len() as f64 * area / source_area.max(1) as f64
        });
        // Bits per pixel that are enough for most videos, and that no video needs.
        let (low, high) = (area * 0.06 / 8.0, area * 0.4 / 8.0);
        Rate {
            target: (of_source.unwrap_or(area * 0.15 / 8.0) * 1.3).clamp(low, high),
            qp: config.qp,
            bytes: 0,
            pictures: 0,
        }
    }

    /// Takes the size of a picture; returns the new quantiser when it changes.
    fn after(&mut self, bytes: usize) -> Option<i32> {
        self.bytes += bytes;
        self.pictures += 1;
        if self.pictures < 15 {
            return None;
        }
        let ratio = self.bytes as f64 / (self.pictures as f64 * self.target);
        (self.bytes, self.pictures) = (0, 0);
        // Six steps halve or double the size, about.
        let step = (ratio.log2() * 4.0).round().clamp(-3.0, 4.0) as i32;
        let qp = (self.qp + step).clamp(18, 38);
        let changed = qp != self.qp;
        self.qp = qp;
        changed.then_some(qp)
    }
}

/// The light that the source says to have.
fn light_of(src: &str, movie: Option<&Movie>) -> Light {
    let first = |place: Option<(u64, usize)>| {
        // A slice is not needed, only what comes before it.
        let read = |(offset, size): (u64, usize)| oc_mp4::read_at(&mut File::open(src).ok()?, offset, size.min(1 << 16)).ok();
        place.and_then(read).unwrap_or_default()
    };
    if let Some(movie) = movie {
        let place = movie.video_track().and_then(|track| track.sample_table().first().copied());
        return Light::of_mp4(movie, &first(place.map(|(offset, size)| (offset, size as usize))));
    }
    let matroska = || {
        let mut movie = oc_mkv::IndexedMovie::open_file(File::open(src).ok()?).ok()?;
        let index = movie.track_index(movie.video_track()?.number)?;
        let place = movie.places().iter().position(|place| place.track == index);
        let first = place.and_then(|place| movie.read(place).ok()).unwrap_or_default();
        Some(Light::of_matroska(&movie.tracks()[index], &first))
    };
    matroska().unwrap_or_default()
}

/// What is still true of the light after an export. Adjustments change how bright
/// the brightest pixel is, but not over what the display can show, as nothing
/// gets brighter than that.
fn light_after(light: Light, color: Color, look: bool) -> Light {
    if !matches!(color.transfer, 16 | 18) {
        return Light::default();
    }
    Light { content: light.content.filter(|_| !look), ..light }
}

fn color_box(color: Color) -> Vec<u8> {
    let [a, b, c] = [color.primaries, color.transfer, color.matrix];
    bx(b"colr", &[b'n', b'c', b'l', b'x', 0, a, 0, b, 0, c, (color.full_range as u8) << 7])
}

fn hvcc(sets: &[Vec<u8>; 3], sei: Option<Vec<u8>>) -> Result<HvcC, String> {
    let sps = oc_hevc::param::Sps::parse_nal(&sets[1]).map_err(|error| format!("SPS: {error}"))?;
    let level = &sps.profile_tier_level;
    let constraints = level.constraint_flags.iter().fold(0u64, |flags, &byte| flags << 8 | byte as u64);
    Ok(HvcC {
        configuration_version: 1,
        general_profile_space: level.profile_space,
        general_tier_flag: level.tier_flag as u8,
        general_profile_idc: level.profile_idc,
        general_profile_compatibility_flags: level.compatibility_flags,
        general_constraint_indicator_flags: constraints << 16,
        general_level_idc: level.level_idc,
        chroma_format: 1,
        bit_depth_luma_minus8: sps.bit_depth_luma as u8 - 8,
        bit_depth_chroma_minus8: sps.bit_depth_chroma as u8 - 8,
        // Rows of blocks can be decoded in parallel.
        parallelism_type: 3,
        num_temporal_layers: 1,
        temporal_id_nested: 1,
        length_size_minus_one: 3,
        arrays: [32, 33, 34, 39]
            .into_iter()
            .zip(sets.iter().cloned().chain(sei))
            .map(|(kind, set)| (kind, kind != 39, vec![set]))
            .collect(),
        ..HvcC::default()
    })
}

/// The size to code: even, with no more than `edge` samples on the short side,
/// and within what the encoder takes.
pub fn export_size(width: usize, height: usize, edge: u32) -> (usize, usize) {
    let short = width.min(height).max(1);
    let long = width.max(height).max(1);
    let mut scale = if edge > 0 && short > edge as usize { edge as f64 / short as f64 } else { 1.0 };
    scale = scale.min(8192.0 / long as f64);
    let even = |v: usize| ((v as f64 * scale / 2.0).round() as usize * 2).clamp(16, 8192).min((v & !1).max(16));
    (even(width), even(height))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two seconds of H.264 with one keyframe, 160x120, and AAC.
    const CLIP: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/av.mp4");

    /// Three seconds with a keyframe in each, and pictures in another order.
    const GOPS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/gop.mp4");

    fn export(name: &str, cfg: &RenderConfig) -> String {
        export_of(CLIP, name, cfg)
    }

    fn export_of(source: &str, name: &str, cfg: &RenderConfig) -> String {
        let out = std::env::temp_dir().join(format!("oc-export-{name}-{}.mp4", std::process::id()));
        let out = out.to_str().unwrap().to_string();
        export_video(source, &out, cfg, &|_| {}, &|| false).unwrap();
        out
    }

    /// Times and pictures from the start of the presentation on.
    fn pictures(path: &str) -> Vec<(i64, usize, usize, Vec<u8>)> {
        let mut player = Player::open(path).unwrap();
        let mut out = Vec::new();
        while let Some(frame) = player.next_video_frame().unwrap() {
            if frame.pts_ns >= 0 {
                let (w, h) = (frame.display_width(), frame.display_height());
                out.push((frame.pts_ns, w, h, frame.to_rgba()));
            }
        }
        out
    }

    fn audio_frames(path: &str) -> usize {
        let mut player = Player::open(path).unwrap();
        let mut frames = 0;
        while let Some(chunk) = player.next_audio(4096).unwrap() {
            frames += chunk.frames();
        }
        frames
    }

    fn difference(a: &[u8], b: &[u8]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(&a, &b)| a.abs_diff(b) as f64).sum::<f64>() / a.len() as f64
    }

    fn trimmed(start_ms: i64, end_ms: i64) -> RenderConfig {
        RenderConfig { trim_start_ns: start_ms * 1_000_000, trim_end_ns: end_ms * 1_000_000, ..Default::default() }
    }

    fn codec(path: &str) -> [u8; 4] {
        oc_mp4::open(path).unwrap().video_track().unwrap().sample_entry.as_ref().unwrap().fourcc
    }

    #[test]
    fn a_cut_at_keyframes_copies_the_samples() {
        let source = pictures(GOPS);
        // The start is a little before a keyframe; the end is between two
        // pictures, after which the next ones are coded with a later one first.
        let out = export_of(GOPS, "cut", &trimmed(960, 2400));
        assert_eq!(codec(&out), *b"avc1");
        let first = source.iter().position(|p| p.0 >= 990_000_000).unwrap();
        let cut = pictures(&out);
        assert!((14..=17).contains(&cut.len()), "{}", cut.len());
        for (a, b) in cut.iter().zip(&source[first..]) {
            assert!((a.0 - (b.0 - source[first].0)).abs() < 100_000, "{} {}", a.0, b.0);
            assert!(a.3 == b.3);
        }
        let shown = oc_mp4::open(&out).unwrap().duration_seconds();
        assert!((1.3..=1.4).contains(&shown), "{shown}");
        assert!((audio_frames(&out) as f64 / 44100.0 - shown).abs() < 0.05);
        std::fs::remove_file(out).unwrap();
    }

    /// The pictures of a cut that begins and ends with whole ones, and whether the
    /// video still has its kind.
    fn cut(source: &str, name: &str, first: usize, end: usize, all: &[(i64, usize, usize, Vec<u8>)]) -> bool {
        // A bit before the pictures, as times are rounded.
        let time = |i: usize| if i == 0 || i == all.len() { 0 } else { all[i].0 - 1_000_000 };
        let cfg = RenderConfig { trim_start_ns: time(first), trim_end_ns: time(end), ..Default::default() };
        let out = export_of(source, name, &cfg);
        let same_kind = codec(&out) == codec(source);
        let made = pictures(&out);
        std::fs::remove_file(out).unwrap();
        same_kind && made.len() == end - first && made.iter().zip(&all[first..end]).all(|(a, b)| a.3 == b.3)
    }

    #[test]
    fn a_cut_anywhere_keeps_every_picture_as_it_is() {
        for (source, name, step) in [(GOPS, "any-avc", 3), (PQ, "any-hevc", 1)] {
            let all = pictures(source);
            for first in (0..all.len() - 1).step_by(step) {
                for end in [first + 1, first + 4, first + 13, all.len()] {
                    let end = end.min(all.len());
                    assert!(cut(source, name, first, end, &all), "{name} {first}..{end}");
                }
            }
        }
    }

    #[test]
    fn samples_that_share_bytes_or_claim_more_are_not_cut_like_that() {
        // All samples of the video are at the same place, or one is larger than the
        // file. Boxes keep their sizes.
        for (table, value) in [(&b"stsz"[..], 40_000u32), (&b"stsz"[..], 0x7FFF_FFFF)] {
            let mut file = std::fs::read(GOPS).unwrap();
            let video = file.windows(4).position(|w| w == b"vmhd").unwrap();
            let at = video + file[video..].windows(4).position(|w| w == table).unwrap() + 4;
            let count = u32::from_be_bytes(file[at + 8..at + 12].try_into().unwrap()) as usize;
            let all = if value > 40_000 { 1 } else { count };
            for entry in file[at + 12..].chunks_exact_mut(4).take(all) {
                entry.copy_from_slice(&value.to_be_bytes());
            }
            let source = std::env::temp_dir().join(format!("oc-shared-{value}-{}.mp4", std::process::id()));
            let source = source.to_str().unwrap();
            std::fs::write(source, &file).unwrap();
            let movie = oc_mp4::open(source).unwrap();
            let track = movie.video_track().unwrap();
            let range = Range { start_ns: 500_000_000, end_ns: 1_500_000_000, cut: true };
            if all > 1 {
                let work = Work { src: source, progress: &|_| panic!("nothing is read"), cancelled: &|| false };
                assert_eq!(Selection::new(&work, &movie, track, range, file.len() as u64).err(), Some(EMPTY));
            }
            // Whatever comes of it, it is not large.
            let out = format!("{source}.out");
            if export_video(source, &out, &trimmed(500, 1500), &|_| {}, &|| false).is_ok() {
                assert!(std::fs::metadata(&out).unwrap().len() < 1 << 20);
                std::fs::remove_file(out).unwrap();
            }
            std::fs::remove_file(source).unwrap();
        }
    }

    #[test]
    fn a_cut_can_be_cancelled_at_any_time() {
        let out = std::env::temp_dir().join(format!("oc-splice-cancel-{}.mp4", std::process::id()));
        for source in [GOPS, PQ] {
            for after in 0..12 {
                let calls = std::cell::Cell::new(0);
                let cancelled = || {
                    calls.set(calls.get() + 1);
                    calls.get() > after
                };
                let cfg = trimmed(300, 900);
                let result = export_video(source, out.to_str().unwrap(), &cfg, &|_| {}, &cancelled);
                assert_eq!(result.unwrap_err(), CANCELLED);
                // Every look at a sample asks once.
                assert!(calls.get() < after + 6, "{after}: {}", calls.get());
                assert!(!out.exists());
            }
        }
    }

    #[test]
    fn progress_does_not_go_back() {
        let out = std::env::temp_dir().join(format!("oc-splice-progress-{}.mp4", std::process::id()));
        let last = std::cell::Cell::new(0);
        let progress = |v: u32| {
            assert!(v >= last.get());
            last.set(v);
        };
        export_video(PQ, out.to_str().unwrap(), &trimmed(300, 900), &progress, &|| false).unwrap();
        assert_eq!(last.get(), 1000);
        std::fs::remove_file(out).unwrap();
    }

    /// Whether the file has a piece of a sample of `source` that is presented
    /// outside of `start..end`, in milliseconds.
    fn assert_only(source: &str, out: &str, start: i64, end: i64, mute: bool) {
        type Pieces<'a> = std::collections::HashSet<&'a [u8]>;
        const PIECE: usize = 8;
        let movie = oc_mp4::open(source).unwrap();
        let bytes = std::fs::read(source).unwrap();
        let written = std::fs::read(out).unwrap();
        let written: Pieces = written.windows(PIECE).collect();
        for track in &movie.tracks {
            let first = track.edit_list[0].media_time;
            let video = &track.handler == b"vide";
            let ms = |ticks: i64| (ticks - first) * 1000 / track.timescale as i64;
            let data = |s: &Source| &bytes[s.offset as usize..s.offset as usize + s.size as usize];
            // What the encoder of the source begins with is not cut away.
            let before = if video || start > 0 { 0 } else { 48 };
            let (inside, outside): (Vec<_>, Vec<_>) = samples_of(track)
                .unwrap_or_else(|_| panic!())
                .list
                .into_iter()
                .partition(|s| (start - before..end).contains(&ms(s.shown())) && (video || !mute));
            let known: Pieces = inside.iter().flat_map(|s| data(s).windows(PIECE)).collect();
            for sample in &outside {
                // Zeros and the like are everywhere, and the name of the encoder
                // is in the first packet and in the header.
                let mut own = data(sample).windows(PIECE).filter(|w| {
                    !known.contains(w)
                        && !b"Lavc63.24.100 libx264".windows(PIECE).any(|name| name == *w)
                        && w.iter().collect::<std::collections::HashSet<_>>().len() > 5
                });
                assert!(own.all(|w| !written.contains(w)), "{start}..{end}: sample at {}", ms(sample.at));
            }
        }
    }

    #[test]
    fn a_cut_leaves_nothing_of_the_rest_in_the_file() {
        for (start, end) in [(0, 1500), (0, 2000), (960, 2400), (1000, 2000), (500, 1500), (1900, 3000), (2000, 0)] {
            for mute in [false, true] {
                let cfg = RenderConfig { mute, ..trimmed(start, end) };
                let out = export_of(GOPS, &format!("rest-{start}-{end}-{mute}"), &cfg);
                assert_only(GOPS, &out, start, if end == 0 { 3000 } else { end }, mute);
                std::fs::remove_file(out).unwrap();
            }
        }
    }

    /// All that is in the sound of a file, also what the file hides, from the first
    /// packet on, and the edit that says what is heard.
    fn all_sound(path: &str) -> (Vec<f32>, usize, i64) {
        let movie = oc_mp4::open(path).unwrap();
        let track = movie.audio_track().unwrap();
        let config = track.sample_entry.as_ref().unwrap().audio_specific_config().unwrap();
        let config = oc_aac::parse_audio_specific_config(config).unwrap();
        let mut decoder = oc_aac::Decoder::new(config).unwrap();
        let bytes = std::fs::read(path).unwrap();
        let mut out = Vec::new();
        for (offset, size) in track.sample_table() {
            decoder.decode_frame(&bytes[offset as usize..][..size as usize], &mut out).unwrap();
        }
        (out, config.channels, track.edit_list.last().map_or(0, |edit| edit.media_time))
    }

    /// Decibels that `b` is off from `a`, below the loudness of `a`.
    fn off(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let power = |v: &mut dyn Iterator<Item = f32>| v.map(|v| (v as f64).powi(2)).sum::<f64>();
        let noise = power(&mut a.iter().zip(b).map(|(a, b)| a - b));
        10.0 * (power(&mut a.iter().copied()) / noise.max(1e-12)).log10()
    }

    #[test]
    fn sound_is_cut_to_the_moment_with_nothing_of_the_rest() {
        let (source, channels, first) = all_sound(GOPS);
        let movie = oc_mp4::open(GOPS).unwrap();
        let rate = movie.audio_track().unwrap().timescale as i64;
        let len = std::fs::metadata(GOPS).unwrap().len();
        let work = Work { src: GOPS, progress: &|_| {}, cancelled: &|| false };
        let out = std::env::temp_dir().join(format!("oc-sound-{}.mp4", std::process::id()));
        let out = out.to_str().unwrap();
        for (from, to) in [(0, 40_000), (1, 5000), (1023, 1025), (22_000, 70_000), (20_480, 40_960), (50_000, 50_001), (100_000, 120_000)] {
            let ns = |ticks: i64| (ticks * 1_000_000_000 + rate - 1) / rate;
            let range = Range { start_ns: ns(from), end_ns: ns(to), cut: true };
            let (selection, info) = audio_track(&work, &movie, range, len).unwrap();
            let mut writer = Mp4Writer::new(File::create(out).unwrap(), vec![info]).unwrap();
            writer.present(0, selection.presented);
            Copier::new(GOPS, selection).unwrap().until(i64::MAX, &mut writer).unwrap();
            writer.finish().unwrap();
            let (cut, _, start) = all_sound(out);
            let at = |ticks: i64| ticks as usize * channels;
            let kept = &source[at(first + from)..at(first + to)];
            let shown = at(start)..at(start) + kept.len();
            // The noise of coding once more is next to a cut, the rest is the same.
            let quality = off(kept, &cut[shown.clone()]);
            assert!(quality > 30.0 || to - from < 10, "{from}..{to}: {quality}");
            let inner = 3 * 1024 * channels;
            if kept.len() > 3 * inner {
                let quality = off(&kept[inner..kept.len() - inner], &cut[shown.start + inner..shown.end - inner]);
                assert!(quality > 100.0, "{from}..{to}: {quality}");
            }
            // Around it there is only what windows spread of the noise. The start of
            // the video is not a cut.
            let loudest = kept.iter().chain(&source[at(22_000)..at(70_000)]).fold(0f32, |a, b| a.max(b.abs()));
            let hidden = if from == 0 { &[][..] } else { &cut[..shown.start] };
            for v in hidden.iter().chain(&cut[shown.end..]) {
                assert!(v.abs() < 0.04 * loudest, "{from}..{to}: {v} of {loudest}");
            }
        }
        std::fs::remove_file(out).unwrap();
    }

    #[test]
    fn the_volume_is_that_of_the_saved_sound() {
        let (source, channels, first) = all_sound(GOPS);
        for (volume, trim) in [(0.5, (0, 0)), (0.25, (500, 1500)), (0.01, (0, 0))] {
            let cfg = RenderConfig { volume, ..trimmed(trim.0, trim.1) };
            let out = export_of(GOPS, &format!("volume-{volume}"), &cfg);
            // The pictures are not coded again for that.
            assert_eq!(codec(&out), *b"avc1");
            let (made, _, start) = all_sound(&out);
            let length = oc_mp4::open(&out).unwrap().audio_track().unwrap().edit_list[0].segment_duration;
            assert!((length as i64 / 90 - if trim.1 == 0 { 3000 } else { 1000 }).abs() < 30, "{length}");
            let from = (first as usize + trim.0 as usize * 441 / 10) * channels;
            let size = 40_000 * channels;
            let expected: Vec<f32> = source[from..from + size].iter().map(|v| v * volume).collect();
            let quality = off(&expected, &made[start as usize * channels..][..size]);
            assert!(quality > 25.0, "{volume}: {quality}");
            std::fs::remove_file(out).unwrap();
        }
        let out = export_of(GOPS, "volume-0", &RenderConfig { volume: 0.0, ..Default::default() });
        assert!(oc_mp4::open(&out).unwrap().audio_track().is_none());
        std::fs::remove_file(out).unwrap();
    }

    #[test]
    fn the_volume_of_lossless_sound_can_change() {
        let source = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/sound/alac.mp4");
        let mut player = Player::open(source).unwrap();
        let channels = player.info().audio.as_ref().unwrap().channels as usize;
        let chunks = std::iter::from_fn(|| player.next_audio(4096).unwrap());
        let played: Vec<f32> = chunks.flat_map(|chunk| chunk.samples).collect();
        assert_eq!(sound::can_code(source), Some(true));
        let mut coder = Coder::new(source, 0, 3_000_000_000, 0.5).unwrap();
        let out = std::env::temp_dir().join(format!("oc-alac-{}.mp4", std::process::id()));
        let mut writer = Mp4Writer::new(File::create(&out).unwrap(), vec![coder.info().unwrap()]).unwrap();
        coder.until(i64::MAX, &mut writer).unwrap();
        writer.finish().unwrap();
        let (made, _, start) = all_sound(out.to_str().unwrap());
        let size = played.len() / channels * 9 / 10 * channels;
        let expected: Vec<f32> = played[..size].iter().map(|v| v * 0.5).collect();
        let quality = off(&expected, &made[start as usize * channels..][..size]);
        assert!(quality > 25.0, "{quality}");
        std::fs::remove_file(out).unwrap();
    }

    #[test]
    fn the_volume_of_a_sound_that_is_not_decoded_cannot_change() {
        let mut file = std::fs::read(GOPS).unwrap();
        let at = file.windows(4).position(|w| w == b"smhd").unwrap();
        let at = at + file[at..].windows(4).position(|w| w == b"mp4a").unwrap();
        file[at..at + 4].copy_from_slice(b"zzzz");
        let at = at + file[at..].windows(4).position(|w| w == b"esds").unwrap();
        file[at..at + 4].copy_from_slice(b"zzzz");
        let source = std::env::temp_dir().join(format!("oc-zzzz-{}.mp4", std::process::id()));
        let source = source.to_str().unwrap();
        std::fs::write(source, &file).unwrap();
        let out = format!("{source}.out");
        let export = |volume| export_video(source, &out, &RenderConfig { volume, ..Default::default() }, &|_| {}, &|| false);
        assert!(export(0.5).unwrap_err().starts_with(SOUND_VOLUME));
        // It is still copied, or left out.
        export(1.0).unwrap();
        assert!(oc_mp4::open(&out).unwrap().audio_track().is_some());
        export(0.0).unwrap();
        std::fs::remove_file(out).unwrap();
        std::fs::remove_file(source).unwrap();
    }

    /// Another program has cut this file with nothing but an edit list.
    fn hidden(name: &str, start_ms: i64, end_ms: i64) -> String {
        let movie = oc_mp4::open(GOPS).unwrap();
        let bytes = std::fs::read(GOPS).unwrap();
        let path = std::env::temp_dir().join(format!("oc-hidden-{name}-{}.mp4", std::process::id()));
        let info = |track: &Track| TrackInfo {
            handler: track.handler,
            timescale: track.timescale,
            sample_entry: track.sample_entry.as_ref().unwrap().raw.clone(),
            width: track.width as u16,
            height: track.height as u16,
            rotation: 0,
        };
        let mut writer = Mp4Writer::new(File::create(&path).unwrap(), movie.tracks.iter().map(info).collect()).unwrap();
        for (index, track) in movie.tracks.iter().enumerate() {
            writer.present(index, Presented {
                delay_ns: 0,
                start: track.edit_list[0].media_time + start_ms * track.timescale as i64 / 1000,
                duration_ns: (end_ms - start_ms) * 1_000_000,
            });
            for s in samples_of(track).unwrap_or_else(|_| panic!()).list {
                let data = &bytes[s.offset as usize..s.offset as usize + s.size as usize];
                writer.sample(index, s.sample, data).unwrap();
            }
        }
        writer.finish().unwrap();
        path.to_str().unwrap().to_string()
    }

    #[test]
    fn what_the_source_hides_is_not_copied() {
        for (start, end, kind) in [(1000, 2000, *b"avc1"), (500, 1500, *b"avc1"), (0, 1400, *b"avc1"), (1600, 3000, *b"avc1")] {
            let source = hidden(&format!("{start}-{end}"), start, end);
            for (what, mute, turns) in [("turn", false, 1), ("mute", true, 0), ("both", true, 2)] {
                let cfg = RenderConfig { mute, quarter_turns: turns, ..Default::default() };
                let out = export_of(&source, &format!("hidden-{start}-{end}-{what}"), &cfg);
                assert_eq!(codec(&out), kind, "{start}..{end}");
                assert_only(&source, &out, 0, end - start, mute);
                // All that the source shows is there.
                let shown = pictures(&out).len() as i64;
                assert!((shown - (end - start) * 12 / 1000).abs() <= 1, "{start}..{end}: {shown}");
                std::fs::remove_file(out).unwrap();
            }
            std::fs::remove_file(source).unwrap();
        }
    }

    #[test]
    fn turning_and_muting_copy_as_well() {
        let source = pictures(CLIP);
        let cfg = RenderConfig { quarter_turns: 1, mute: true, ..Default::default() };
        let out = export("turn", &cfg);
        let movie = oc_mp4::open(&out).unwrap();
        assert_eq!((movie.tracks.len(), movie.video_track().unwrap().rotation), (1, 90));
        let turned = pictures(&out);
        assert_eq!((turned.len(), turned[0].1, turned[0].2), (source.len(), 120, 160));
        let expected = crate::video_edit::rotate_rgba_cw(source[5].3.clone(), 160, 120, 90).2;
        assert!(turned[5].3 == expected);
        std::fs::remove_file(out).unwrap();
    }

    #[test]
    fn an_edited_video_keeps_size_times_and_sound() {
        let source = pictures(CLIP);
        let mut cfg = RenderConfig { flip_h: true, trim_start_ns: 500_000_000, ..Default::default() };
        cfg.adjustments[4] = 0.01;
        let out = export("edit", &cfg);
        let movie = oc_mp4::open(&out).unwrap();
        let track = movie.video_track().unwrap();
        assert_eq!((track.width, track.height), (160, 120));
        assert_eq!(track.sample_entry.as_ref().unwrap().fourcc, *b"hvc1");
        let edited = pictures(&out);
        let expected: Vec<_> = source.iter().filter(|p| p.0 >= 500_000_000).collect();
        assert_eq!(edited.len(), expected.len());
        for (a, b) in edited.iter().zip(&expected) {
            assert!((a.0 - (b.0 - 500_000_000)).abs() < 100_000);
            let flipped = crate::video_edit::flip_rgba_horizontal(b.3.clone(), 160, 120);
            let off = difference(&a.3, &flipped);
            assert!(off < 6.0, "{off}");
        }
        assert!((audio_frames(&out) as f64 / 44100.0 - 1.5).abs() < 0.03);
        std::fs::remove_file(out).unwrap();
    }

    /// Stereo sound of 16 bits, of which no two moments are the same, in chunks of
    /// these sizes. The last size repeats. Between two chunks there can be a gap.
    fn raw_sound(name: &str, moments: u32, chunks: &[u32], gap: usize) -> (String, Vec<u8>) {
        let samples: Vec<u8> = (0..moments).flat_map(|i| [i as u8, (i >> 8) as u8, (i >> 16) as u8, 1]).collect();
        let path = std::env::temp_dir().join(format!("oc-pcm-{name}-{}.mov", std::process::id()));
        let words = |v: &[u32]| v.iter().flat_map(|v| v.to_be_bytes()).collect::<Vec<u8>>();
        let full = |kind: &[u8; 4], v: &[u32]| bx(kind, &[&[0; 4][..], &words(v)].concat());
        let head = bx(b"ftyp", b"qt  \0\0\0\0qt  isom");
        let (mut data, mut places, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let mut left = moments;
        while left > 0 {
            let size = chunks.get(places.len()).or(chunks.last()).copied().unwrap().min(left);
            places.push((head.len() + 8 + data.len()) as u32);
            runs.extend([places.len() as u32, size, 1]);
            let from = (moments - left) as usize * 4;
            data.extend(&samples[from..from + size as usize * 4]);
            data.extend(vec![0xEE; gap]);
            left -= size;
        }
        let entry = sound_entry(b"sowt", 2, 48_000, &[]);
        let count = places.len() as u32;
        let tables = [
            bx(b"stsd", &[words(&[0, 1]), entry].concat()),
            full(b"stts", &[1, moments, 1]),
            full(b"stsc", &[vec![count], runs].concat()),
            full(b"stsz", &[4, moments]),
            full(b"stco", &[vec![count], places].concat()),
        ];
        let media = [
            full(b"mdhd", &[0, 0, 48_000, moments, 0]),
            bx(b"hdlr", b"\0\0\0\0\0\0\0\0soun\0\0\0\0\0\0\0\0\0\0\0\0\0"),
            bx(b"minf", &bx(b"stbl", &tables.concat())),
        ];
        let movie = [full(b"mvhd", &[0, 0, 48_000, moments]), bx(b"trak", &bx(b"mdia", &media.concat()))].concat();
        let file = [head, bx(b"mdat", &data), bx(b"moov", &movie)].concat();
        std::fs::write(&path, file).unwrap();
        (path.to_str().unwrap().to_string(), samples)
    }

    #[test]
    fn uncompressed_sound_is_cut_to_the_moment() {
        // Also where the first or the last chunk has a single moment, and where
        // chunks do not follow each other in the file.
        let cases: [(&str, &[u32], usize); 6] = [
            ("large", &[5000], 0),
            ("first", &[1, 7000], 0),
            ("first-apart", &[1, 7000], 3),
            ("single", &[1], 0),
            ("single-apart", &[1], 5),
            ("mixed", &[1, 3, 1, 90_000, 1], 1),
        ];
        for (name, chunks, gap) in cases {
            let moments = 100_001;
            let (source, all) = raw_sound(name, moments, chunks, gap);
            let movie = oc_mp4::open(&source).unwrap();
            let file = std::fs::read(&source).unwrap();
            for (from, to) in [(0, 1), (1, 2), (48_000, 72_000), (0, moments as usize), (99_999, 100_001), (4095, 4097)] {
                let ns = |moment: usize| (moment as i64 * 1_000_000_000 + 47_999) / 48_000;
                let range = Range { start_ns: ns(from), end_ns: ns(to), cut: true };
                let work = Work { src: &source, progress: &|_| {}, cancelled: &|| false };
                let (selection, info) = audio_track(&work, &movie, range, file.len() as u64).unwrap();
                // Through the writer, as what counts is the saved file.
                let out = format!("{source}.cut");
                let mut writer = Mp4Writer::new(File::create(&out).unwrap(), vec![info]).unwrap();
                writer.present(0, selection.presented);
                let mut copier = Copier::new(&source, selection).unwrap();
                copier.until(i64::MAX, &mut writer).unwrap();
                writer.finish().unwrap();
                let saved = std::fs::read(&out).unwrap();
                let data = saved.windows(4).position(|w| w == b"mdat").unwrap() + 12;
                let end = saved.windows(4).rposition(|w| w == b"moov").unwrap() - 4;
                assert!(saved[data..end] == all[from * 4..to * 4], "{name} {from}..{to}: {} bytes", end - data);
                let cut = oc_mp4::open(&out).unwrap();
                assert_eq!(cut.tracks[0].stsz.len(), to - from, "{name}");
                std::fs::remove_file(out).unwrap();
            }
            std::fs::remove_file(source).unwrap();
        }
    }

    #[test]
    fn packets_of_one_size_are_not_raw_sound() {
        let (source, _) = raw_sound("amr", 5000, &[1000], 0);
        let mut file = std::fs::read(&source).unwrap();
        let at = file.windows(4).rposition(|w| w == b"sowt").unwrap();
        for (kind, raw) in [(b"sowt", true), (b"twos", true), (b"samr", false), (b"ima4", false), (b"zzzz", false)] {
            file[at..at + 4].copy_from_slice(kind);
            std::fs::write(&source, &file).unwrap();
            let movie = oc_mp4::open(&source).unwrap();
            let samples = samples_of(movie.audio_track().unwrap()).unwrap_or_else(|_| panic!());
            assert_eq!(samples.raw, raw);
            let range = Range { start_ns: 20_000_000, end_ns: 80_000_000, cut: true };
            let work = Work { src: &source, progress: &|_| {}, cancelled: &|| false };
            let cut = audio_track(&work, &movie, range, file.len() as u64).map(|cut| cut.0.samples[0].at);
            let expected = if raw { Ok(0) } else { Err(Refused::Uncut) };
            assert_eq!(cut, expected, "{}", String::from_utf8_lossy(kind));
        }
        std::fs::remove_file(source).unwrap();
    }

    #[test]
    fn frames_of_mp3_have_nothing_of_later_ones() {
        for source in ["mp3.mp4", "mp3-22050.mp4"] {
            let source = format!("{}/tests/fixtures/sound/{source}", env!("CARGO_MANIFEST_DIR"));
            let file = std::fs::read(&source).unwrap();
            let movie = oc_mp4::open(&source).unwrap();
            let track = movie.audio_track().unwrap();
            let all = samples_of(track).unwrap_or_else(|_| panic!()).list;
            let data = |s: &Source| file[s.offset as usize..][..s.size as usize].to_vec();
            // Mono: 17 bytes of side information, or 9, after the header.
            let (head, first) = if track.timescale == 44_100 { (21, true) } else { (13, false) };
            let borrowed = |s: &Source| {
                let data = data(s);
                if first { (data[4] as usize) << 1 | data[5] as usize >> 7 } else { data[4] as usize }
            };
            let out = std::env::temp_dir().join(format!("oc-mp3-{}-{}.mp4", track.timescale, std::process::id()));
            let out = out.to_str().unwrap();
            let work = Work { src: &source, progress: &|_| {}, cancelled: &|| false };
            let mut most = 0;
            for end_ms in (700..2900).step_by(37) {
                let range = Range { start_ns: 400_000_000, end_ns: end_ms * 1_000_000, cut: true };
                let (selection, info) = audio_track(&work, &movie, range, file.len() as u64).unwrap();
                let offsets: Vec<u64> = selection.samples.iter().map(|s| s.offset).collect();
                let place = |offset: u64| all.iter().position(|s| s.offset == offset).unwrap();
                let (begin, end) = (place(offsets[0]), place(*offsets.last().unwrap()) + 1);
                let mut writer = Mp4Writer::new(File::create(out).unwrap(), vec![info]).unwrap();
                writer.present(0, selection.presented);
                Copier::new(&source, selection).unwrap().until(i64::MAX, &mut writer).unwrap();
                writer.finish().unwrap();
                // Without heads, frames are one stream of data. What the next one
                // borrowed from it is gone, and all before that is the same.
                let saved = std::fs::read(out).unwrap();
                let cut = samples_of(oc_mp4::open(out).unwrap().audio_track().unwrap()).unwrap_or_else(|_| panic!()).list;
                assert_eq!(cut.len(), end - begin);
                let old: Vec<u8> = all[begin..end].iter().flat_map(|s| data(s)[head..].to_vec()).collect();
                let new: Vec<u8> = cut.iter().flat_map(|s| saved[s.offset as usize + head..][..s.size as usize - head].to_vec()).collect();
                let kept = old.len() - borrowed(&all[end]);
                assert!(old[..kept] == new[..kept] && new[kept..].iter().all(|&v| v == 0), "{end_ms}");
                most = most.max(old.len() - kept);
                let mut player = Player::open(out).unwrap();
                while player.next_audio(4096).unwrap().is_some() {}
                assert_eq!(player.lost_audio(), 0);
            }
            assert!(most > 100, "{most}");
            std::fs::remove_file(out).unwrap();
        }
    }

    /// Files of 3 s with a loud tone, a quiet one from 1 s to 2 s, and a loud one.
    fn sounds() -> Vec<String> {
        let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/sound");
        let files = std::fs::read_dir(folder).unwrap().map(|file| file.unwrap().path().to_str().unwrap().to_string());
        let mut files: Vec<String> = files.collect();
        files.sort();
        assert_eq!(files.len(), 9);
        files
    }

    /// Cuts the sound of a file as it is now, and looks for what may not be in the new
    /// one. Returns whether packets were copied.
    fn leaves_nothing(source: &str, file: &[u8], from_ms: i64, to_ms: i64) -> bool {
        let out = format!("{source}.cut");
        let Some(movie) = mp4(source) else { return false };
        let range = Range { start_ns: from_ms * 1_000_000, end_ns: to_ms * 1_000_000, cut: true };
        let work = Work { src: source, progress: &|_| {}, cancelled: &|| false };
        let Ok((selection, info)) = audio_track(&work, &movie, range, file.len() as u64) else { return false };
        let track = movie.audio_track().unwrap();
        let shown = Shown::of(&movie, track).unwrap();
        let ticks = |ms: i64| ((ms as i128 * 1_000_000 - shown.delay_ns as i128) * track.timescale as i128 / 1_000_000_000) as i64 + shown.first;
        let (from, to) = (ticks(from_ms), ticks(to_ms));
        let mut writer = Mp4Writer::new(File::create(&out).unwrap(), vec![info]).unwrap();
        writer.present(0, selection.presented);
        // Sizes were checked, so nothing can fail.
        Copier::new(source, selection).unwrap().until(i64::MAX, &mut writer).unwrap();
        writer.finish().unwrap();
        let written = std::fs::read(&out).unwrap();
        assert!(written.len() < file.len() + 70_000);
        let new = oc_mp4::open(&out).map(|movie| samples_of(movie.audio_track().unwrap()).unwrap_or_else(|_| panic!()).list).unwrap();
        // Pieces of packets that are outside, and of other tracks, unless they are
        // inside as well.
        const PIECE: usize = 8;
        let all = samples_of(track).unwrap_or_else(|_| panic!()).list;
        let data = |s: &Source| file.get(s.offset as usize..s.offset as usize + s.size as usize).unwrap_or_default();
        let outside = |s: &Source| s.at + s.sample.duration as i64 * s.sample.count as i64 <= from.max(0) || s.at >= to;
        let inside: std::collections::HashSet<&[u8]> = all.iter().filter(|s| !outside(s)).flat_map(|s| data(s).windows(PIECE)).collect();
        let packets = new.iter().map(|s| &written[s.offset as usize..][..s.size as usize]);
        let written: std::collections::HashSet<&[u8]> = packets.flat_map(|data| data.windows(PIECE)).collect();
        std::fs::remove_file(&out).unwrap();
        let others = movie.tracks.iter().filter(|other| !std::ptr::eq(*other, track));
        let others = others.flat_map(|other| samples_of(other).map_or(Vec::new(), |samples| samples.list));
        // What the encoder begins with may stay when the start is not cut.
        let gone = all.iter().filter(|s| outside(s) && (from_ms > 0 || s.at >= to)).cloned().chain(others);
        for source in gone {
            for piece in data(&source).windows(PIECE) {
                let varied = piece.iter().collect::<std::collections::HashSet<_>>().len() > 5;
                assert!(!varied || inside.contains(piece) || !written.contains(piece), "{from_ms}..{to_ms}: packet at {} of {from}..{to}", source.at);
            }
        }
        true
    }

    #[test]
    fn known_sound_is_cut_with_nothing_of_the_rest() {
        for source in sounds() {
            let file = std::fs::read(&source).unwrap();
            let copy = std::env::temp_dir().join(format!("oc-known-{}.mp4", std::process::id()));
            let copy = copy.to_str().unwrap();
            std::fs::write(copy, &file).unwrap();
            for (from, to) in [(1000, 2000), (333, 1777), (0, 1500), (1500, 2999), (1234, 2345)] {
                assert!(leaves_nothing(copy, &file, from, to), "{source} {from}..{to}");
            }
            std::fs::remove_file(copy).unwrap();
        }
    }

    #[test]
    fn damaged_tables_do_not_bring_back_what_was_cut_away() {
        let mut state = 11u64;
        let mut random = move |below: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize % below.max(1)
        };
        let path = std::env::temp_dir().join(format!("oc-tables-{}.mp4", std::process::id()));
        let path = path.to_str().unwrap();
        let (raw, _) = raw_sound("tables", 60_000, &[1000], 0);
        let mut copied = 0;
        for source in sounds().iter().map(String::as_str).chain([GOPS, &raw]) {
            let file = std::fs::read(source).unwrap();
            let tables: Vec<usize> = [b"stts", b"stsz", b"stsc", b"stco", b"elst", b"mdhd", b"stsd"]
                .iter()
                .flat_map(|name| file.windows(4).enumerate().filter(|(_, w)| w == name).map(|(at, _)| at).collect::<Vec<_>>())
                .collect();
            for _ in 0..400 {
                let mut bad = file.clone();
                for _ in 0..1 + random(3) {
                    let table = tables[random(tables.len())];
                    let size = u32::from_be_bytes(file[table - 4..table].try_into().unwrap()) as usize;
                    // A whole number, a small change of one, or any byte.
                    let at = table + 12 + random((size - 16) / 4 + 1) * 4;
                    let Some(word) = bad.get_mut(at..at + 4) else { continue };
                    let old = u32::from_be_bytes(word[..].try_into().unwrap());
                    let other = u32::from_be_bytes(file[(table + 12 + random((size - 16) / 4) * 4).min(file.len() - 4)..][..4].try_into().unwrap());
                    let new = match random(5) {
                        0 => 0,
                        1 => old.wrapping_add(random(9) as u32).wrapping_sub(4),
                        2 => other,
                        3 => random(1 << 16) as u32,
                        _ => old ^ 1 << random(32),
                    };
                    word.copy_from_slice(&new.to_be_bytes());
                }
                std::fs::write(path, &bad).unwrap();
                let from = random(1500) as i64;
                copied += leaves_nothing(path, &bad, from, from + 200 + random(1200) as i64) as usize;
            }
        }
        std::fs::remove_file(raw).unwrap();
        std::fs::remove_file(path).unwrap();
        // Many still can be cut.
        assert!(copied > 1000, "{copied}");
    }

    /// Frames of MP3 in a Matroska file, `laced` ones in each block.
    fn laced(laced: usize) -> Vec<u8> {
        let source = format!("{}/tests/fixtures/sound/mp3-22050.mp4", env!("CARGO_MANIFEST_DIR"));
        let file = std::fs::read(&source).unwrap();
        let movie = oc_mp4::open(&source).unwrap();
        let frames: Vec<&[u8]> =
            movie.audio_track().unwrap().sample_table().iter().map(|&(at, size)| &file[at as usize..][..size as usize]).collect();
        fn element(id: &[u8], data: &[u8]) -> Vec<u8> {
            [id, &(data.len() as u32 | 0x1000_0000).to_be_bytes(), data].concat()
        }
        let track = [
            element(&[0xD7], &[1]),
            element(&[0x73, 0xC5], &[1]),
            element(&[0x83], &[2]),
            element(&[0x86], b"A_MPEG/L3"),
            element(&[0xE1], &[element(&[0xB5], &22_050f32.to_be_bytes()), element(&[0x9F], &[1])].concat()),
        ];
        let mut clusters = Vec::new();
        for (index, block) in frames.chunks(laced).enumerate() {
            let time = (index * laced * 576 * 1000 + 11_025) / 22_050;
            let mut data = vec![0x81, 0, 0, 0x80];
            if laced > 1 {
                // Sizes one after the other, but for the last.
                data[3] |= 0x02;
                data.push(block.len() as u8 - 1);
                for frame in &block[..block.len() - 1] {
                    data.extend(vec![255; frame.len() / 255]);
                    data.push((frame.len() % 255) as u8);
                }
            }
            data.extend(block.concat());
            let cluster = [element(&[0xE7], &(time as u32).to_be_bytes()), element(&[0xA3], &data)].concat();
            clusters.extend(element(&[0x1F, 0x43, 0xB6, 0x75], &cluster));
        }
        let info = element(&[0x15, 0x49, 0xA9, 0x66], &element(&[0x2A, 0xD7, 0xB1], &1_000_000u32.to_be_bytes()));
        let tracks = element(&[0x16, 0x54, 0xAE, 0x6B], &element(&[0xAE], &track.concat()));
        let segment = [info, tracks, clusters].concat();
        [element(&[0x1A, 0x45, 0xDF, 0xA3], &element(&[0x42, 0x82], b"matroska")), element(&[0x18, 0x53, 0x80, 0x67], &segment)].concat()
    }

    #[test]
    fn laced_packets_without_times_are_not_copied_at_a_cut() {
        let path = std::env::temp_dir().join(format!("oc-laced-{}.mkv", std::process::id()));
        let path = path.to_str().unwrap();
        for (count, fits) in [(1, true), (4, false)] {
            let file = laced(count);
            std::fs::write(path, &file).unwrap();
            let range = |cut| Range { start_ns: 500_000_000, end_ns: 1_500_000_000, cut };
            let cut = matroska_audio(path, range(true), file.len() as u64);
            if fits {
                let samples = cut.unwrap().0.samples;
                let last = samples.last().unwrap();
                assert!(samples.len() > 30 && last.at + samples[0].at < 22_050);
            } else {
                assert_eq!(cut.err(), Some(Refused::Uncut));
            }
            // All of it can be copied, and any part can be coded again.
            let whole = Range { start_ns: 0, end_ns: 10_000_000_000, cut: false };
            assert_eq!(matroska_audio(path, whole, file.len() as u64).unwrap().0.samples.len(), 117);
            assert_eq!(sound::can_code(path), Some(true));
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn sound_in_too_many_parts_is_an_error_and_not_silence() {
        // Three million and one moments that do not follow each other.
        let (source, _) = raw_sound("parts", MAX_SAMPLES as u32 + 1, &[1], 1);
        let movie = oc_mp4::open(&source).unwrap();
        assert!(samples_of(movie.audio_track().unwrap()).is_err());
        let out = format!("{source}.out");
        let error = export_video(&source, &out, &RenderConfig::default(), &|_| {}, &|| false).unwrap_err();
        assert!(error.starts_with(SOUND_PARTS), "{error}");
        std::fs::remove_file(source).unwrap();
        // As many that do follow each other are a few runs.
        let (source, _) = raw_sound("whole", MAX_SAMPLES as u32 + 1, &[1], 0);
        let movie = oc_mp4::open(&source).unwrap();
        let samples = samples_of(movie.audio_track().unwrap()).unwrap_or_else(|_| panic!());
        assert_eq!((samples.raw, samples.list.len()), (true, MAX_SAMPLES / 4096 + 1));
        std::fs::remove_file(source).unwrap();
    }

    /// Two times twelve pictures of HEVC with ten bits, the PQ curve and what is
    /// known of the display and the light.
    const PQ: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/pq.mp4");

    #[test]
    fn hdr_stays_hdr() {
        let mut source = Player::open(PQ).unwrap();
        let first = source.next_video_frame().unwrap().unwrap();
        let light = light_of(PQ, mp4(PQ).as_ref());
        assert_eq!((light.peak(), light.content), (Some(1000.0), Some([3, 32, 1, 44])));
        let look = RenderConfig { filter: 1, export_edge: 72, ..Default::default() };
        for (name, cfg, size) in [
            ("hdr-flip", RenderConfig { flip_h: true, ..Default::default() }, (192, 108)),
            ("hdr-turn", RenderConfig { flip_h: true, quarter_turns: 3, ..Default::default() }, (108, 192)),
            ("hdr-look", look, (128, 72)),
        ] {
            let out = export_of(PQ, name, &cfg);
            let movie = oc_mp4::open(&out).unwrap();
            let entry = movie.video_track().unwrap().sample_entry.as_ref().unwrap();
            let config = entry.hvc_c.as_ref().unwrap();
            assert_eq!((config.general_profile_idc, config.bit_depth_luma_minus8, config.bit_depth_chroma_minus8), (2, 2, 2));
            let color = entry.colr.unwrap();
            assert_eq!((color.primaries, color.transfer, color.matrix, color.full_range), (9, 16, 9, false));
            let after = light_of(&out, Some(&movie));
            // The brightest pixel is another one with a filter.
            assert_eq!(after, Light { content: light.content.filter(|_| !cfg.look_active()), ..light });
            // Said by the video itself as well.
            assert_eq!(config.arrays.last().map(|array| array.0), Some(39));
            let mut player = Player::open(&out).unwrap();
            let picture = player.next_video_frame().unwrap().unwrap();
            assert_eq!((picture.width(), picture.height(), picture.bit_depth()), (size.0, size.1, 10));
            assert_eq!(picture.frame.info.color, first.frame.info.color);
            if name == "hdr-flip" {
                let (a, b) = (first.to_planar(), picture.to_planar());
                let sample = |data: &[u8], i: usize| u16::from_le_bytes([data[2 * i], data[2 * i + 1]]) as f64;
                let off = |(x, y): (usize, usize)| (sample(&a, y * 192 + 191 - x) - sample(&b, y * 192 + x)).abs();
                let off = (0..192 * 108).map(|i| off((i % 192, i / 192))).sum::<f64>() / (192.0 * 108.0);
                assert!(off < 8.0, "{off}");
            }
            std::fs::remove_file(out).unwrap();
        }
    }

    #[test]
    fn a_smaller_size_is_never_copied() {
        let cfg = RenderConfig { export_edge: 60, quarter_turns: 1, ..Default::default() };
        let out = export("smaller", &cfg);
        let movie = oc_mp4::open(&out).unwrap();
        let track = movie.video_track().unwrap();
        assert_eq!((track.width, track.height, codec(&out)), (60, 80, *b"hvc1"));
        std::fs::remove_file(out).unwrap();
    }

    #[test]
    fn sizes_are_even_and_limited() {
        assert_eq!(export_size(3840, 2160, 0), (3840, 2160));
        assert_eq!(export_size(3840, 2160, 1080), (1920, 1080));
        assert_eq!(export_size(2160, 3840, 720), (720, 1280));
        assert_eq!(export_size(1081, 607, 0), (1080, 606));
        assert_eq!(export_size(640, 480, 1080), (640, 480));
        assert_eq!(export_size(12000, 6000, 0), (8192, 4096));
        assert_eq!(export_size(10, 7, 0), (16, 16));
    }

    #[test]
    fn a_cancelled_or_failed_export_leaves_no_file() {
        let out = std::env::temp_dir().join(format!("oc-export-cancel-{}.mp4", std::process::id()));
        let path = out.to_str().unwrap();
        let mut cfg = RenderConfig::default();
        assert!(export_video(CLIP, path, &cfg, &|_| {}, &|| true).is_err());
        assert!(!out.exists());
        cfg.filter = 4;
        let calls = std::cell::Cell::new(0);
        let cancelled = || {
            calls.set(calls.get() + 1);
            calls.get() > 3
        };
        assert_eq!(export_video(CLIP, path, &cfg, &|_| {}, &cancelled).unwrap_err(), CANCELLED);
        assert!(!out.exists());
        assert!(export_video("/nowhere.mp4", path, &cfg, &|_| {}, &|| false).is_err());
        let full = failed("write")(io::Error::from_raw_os_error(28));
        assert!(full.starts_with(NO_SPACE), "{full}");
    }
}
