//! Writes an edited video to a new file.
//!
//! A shorter, turned or silent video keeps its samples: they are copied from the
//! last keyframe on, and an edit list says where to begin, so any cut is exact
//! and nothing loses quality. Everything else is decoded, edited and coded again
//! in the size of the source, on several threads. Either way the memory that this
//! takes does not depend on the length of the video.

use std::fs::File;
use std::io;
use std::sync::mpsc;

use oc_hevc_enc::{VideoConfig, VideoEncoder};
use oc_mp4::hvcc::HvcC;
use oc_mp4::{Movie, Track};
use oc_player::Player;

use crate::mp4_writer::{Mp4Writer, Presented, Sample, TrackInfo};
use crate::video_edit::{
    build_audio_sample_entry, build_video_sample_entry, hvc1_entry_from_hvcc, process_frame_upright,
    scale_rgba, RenderConfig,
};

/// What the message of an error starts with when the storage is full.
pub const NO_SPACE: &str = "EXPORT_NO_SPACE";

const CANCELLED: &str = "Export cancelled";
/// Tracks take turns in the file after this long.
const TURN_NS: i64 = 500_000_000;
/// Times of pictures that are coded again.
const TIMESCALE: u32 = 90_000;

fn failed(what: &str) -> impl Fn(io::Error) -> String + '_ {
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
    let movie = oc_mp4::open(src).ok();
    let file_len = std::fs::metadata(src).map_or(0, |metadata| metadata.len());
    let unchanged_pictures = !cfg.look_active() && !cfg.flip_h && !cfg.aspect_active();
    let copy = movie.as_ref().filter(|_| unchanged_pictures).and_then(|movie| CopyPlan::new(movie, cfg, file_len));
    let result = match copy {
        Some(plan) => plan.run(src, out, progress, cancelled),
        None => encode(src, out, movie.as_ref(), file_len, cfg, progress, cancelled),
    };
    if result.is_err() {
        let _ = std::fs::remove_file(out);
    } else {
        progress(1000);
    }
    result
}

// -------------------------------------------------------------------- Copying

struct Source {
    offset: u64,
    size: u32,
    sample: Sample,
    /// Time of decoding, in ticks.
    at: i64,
}

fn samples_of(track: &Track) -> Vec<Source> {
    let runs = |total: usize, runs: Vec<(u32, i64)>| {
        runs.into_iter().flat_map(|(count, v)| std::iter::repeat(v).take(count as usize)).chain(std::iter::repeat(0)).take(total)
    };
    let table = track.sample_table();
    let durations = runs(table.len(), track.stts.iter().map(|&(n, v)| (n, v as i64)).collect());
    let offsets = runs(table.len(), track.ctts.iter().map(|&(n, v)| (n, v as i64)).collect());
    let mut at = 0;
    table
        .into_iter()
        .zip(durations.zip(offsets))
        .enumerate()
        .map(|(index, ((offset, size), (duration, composition)))| {
            let sample = Sample {
                duration: duration as u32,
                offset: composition as i32,
                sync: track.is_sync(index as u32),
            };
            at += duration;
            Source { offset, size, sample, at: at - duration }
        })
        .collect()
}

/// The samples of a track that a part of the video needs, and what of them is
/// presented.
struct Selection {
    samples: Vec<Source>,
    presented: Presented,
    timescale: u32,
}

impl Selection {
    fn new(movie: &Movie, track: &Track, start_ns: i64, end_ns: i64, file_len: u64) -> Option<Selection> {
        let timescale = track.timescale;
        if timescale == 0 {
            return None;
        }
        let ticks = |ns: i64| (ns as i128 * timescale as i128 / 1_000_000_000) as i64;
        // An empty edit delays the track, and the next one says where it starts.
        let empty = track.edit_list.iter().take_while(|edit| edit.media_time < 0);
        let delay_ns = empty
            .map(|edit| edit.segment_duration as i128 * 1_000_000_000 / movie.timescale.max(1) as i128)
            .sum::<i128>() as i64;
        let first = track.edit_list.iter().find(|edit| edit.media_time >= 0).map_or(0, |edit| edit.media_time);
        if end_ns <= delay_ns.max(start_ns) {
            return None;
        }
        let from = first + ticks((start_ns - delay_ns).max(0));
        let to = first + ticks(end_ns - delay_ns);
        let mut samples = samples_of(track);
        let shown = |source: &Source| source.at + source.sample.offset as i64;
        let (begin, end) = if &track.handler == b"vide" {
            (
                samples.iter().rposition(|s| s.sample.sync && shown(s) <= from).unwrap_or(0),
                samples.iter().rposition(|s| shown(s) < to)? + 1,
            )
        } else {
            // Decoders of audio need a little of what comes before.
            let begin = samples.iter().rposition(|s| s.at <= from).unwrap_or(0).saturating_sub(2);
            (begin, samples.iter().rposition(|s| s.at < to)? + 1)
        };
        if begin >= end || samples[begin..end].iter().any(|s| s.offset.saturating_add(s.size as u64) > file_len) {
            return None;
        }
        samples.truncate(end);
        samples.drain(..begin);
        let base = samples[0].at;
        samples.iter_mut().for_each(|sample| sample.at -= base);
        let delay_ns = (delay_ns - start_ns).max(0);
        Some(Selection {
            samples,
            presented: Presented { delay_ns, start: from - base, duration_ns: end_ns - start_ns - delay_ns },
            timescale,
        })
    }

    fn time_ns(&self, index: usize) -> i64 {
        let ticks = self.samples[index].at - self.presented.start;
        (ticks as i128 * 1_000_000_000 / self.timescale as i128) as i64 + self.presented.delay_ns
    }
}

/// Copies the samples of a track that come before a time.
struct Copier {
    file: File,
    selection: Selection,
    next: usize,
    track: usize,
}

impl Copier {
    fn until(&mut self, ns: i64, writer: &mut Mp4Writer) -> Result<u64, String> {
        let mut bytes = 0;
        while self.next < self.selection.samples.len() && self.selection.time_ns(self.next) < ns {
            let source = &self.selection.samples[self.next];
            let data = oc_mp4::read_at(&mut self.file, source.offset, source.size as usize)
                .map_err(|error| format!("read source: {error}"))?;
            writer.sample(self.track, source.sample, &data).map_err(failed("write export"))?;
            bytes += data.len() as u64;
            self.next += 1;
        }
        Ok(bytes)
    }

    fn done(&self) -> bool {
        self.next == self.selection.samples.len()
    }
}

struct CopyPlan {
    video: Selection,
    audio: Option<Selection>,
    tracks: Vec<TrackInfo>,
}

fn audio_track(movie: &Movie, start_ns: i64, end_ns: i64, file_len: u64) -> Option<(Selection, TrackInfo)> {
    let track = movie.audio_track()?;
    let sample_entry = build_audio_sample_entry(track.sample_entry.as_ref()?)?;
    let info = TrackInfo {
        handler: *b"soun",
        timescale: track.timescale,
        sample_entry,
        width: 0,
        height: 0,
        rotation: 0,
    };
    Some((Selection::new(movie, track, start_ns, end_ns, file_len)?, info))
}

impl CopyPlan {
    /// `None` when the samples are of a kind that cannot be copied.
    fn new(movie: &Movie, cfg: &RenderConfig, file_len: u64) -> Option<CopyPlan> {
        let track = movie.video_track().filter(|track| &track.handler == b"vide")?;
        let size = |v: u32| u16::try_from(v).ok();
        let entry = track.sample_entry.as_ref()?;
        let sample_entry = build_video_sample_entry(entry, entry.width, entry.height)?;
        let duration_ns = presented_duration_ns(movie, track);
        let (start_ns, end_ns) = cfg.trim_range(duration_ns);
        let video = Selection::new(movie, track, start_ns, end_ns, file_len)?;
        let mut tracks = vec![TrackInfo {
            handler: *b"vide",
            timescale: track.timescale,
            sample_entry,
            width: size(track.width)?,
            height: size(track.height)?,
            rotation: (track.rotation + 90 * cfg.quarter_turns as u16) % 360,
        }];
        let audio = if cfg.mute { None } else { audio_track(movie, start_ns, end_ns, file_len) };
        let audio = audio.map(|(selection, info)| {
            tracks.push(info);
            selection
        });
        Some(CopyPlan { video, audio, tracks })
    }

    fn run(
        self,
        src: &str,
        out: &str,
        progress: &dyn Fn(u32),
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(), String> {
        let mut writer = File::create(out)
            .and_then(|file| Mp4Writer::new(file, self.tracks))
            .map_err(failed("create export"))?;
        let mut copiers = Vec::new();
        let mut total = 0;
        for (track, selection) in [Some(self.video), self.audio].into_iter().flatten().enumerate() {
            writer.present(track, selection.presented);
            total += selection.samples.iter().map(|sample| sample.size as u64).sum::<u64>();
            let file = File::open(src).map_err(|error| format!("open source: {error}"))?;
            copiers.push(Copier { file, selection, next: 0, track });
        }
        let mut copied = 0;
        // Samples before the first that is shown have times below zero.
        let mut until = copiers.iter().map(|copier| copier.selection.time_ns(0)).min().unwrap_or(0);
        while copiers.iter().any(|copier| !copier.done()) {
            if cancelled() {
                return Err(CANCELLED.to_string());
            }
            until += TURN_NS;
            for copier in &mut copiers {
                copied += copier.until(until, &mut writer)?;
            }
            progress((copied * 990 / total.max(1)) as u32);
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
    yuv: Vec<u8>,
    width: usize,
    height: usize,
    /// From the start of the export.
    at_ns: i64,
    duration_ns: i64,
}

fn encode(
    src: &str,
    out: &str,
    movie: Option<&Movie>,
    file_len: u64,
    cfg: &RenderConfig,
    progress: &dyn Fn(u32),
    cancelled: &dyn Fn() -> bool,
) -> Result<(), String> {
    let mut player = Player::open(src).map_err(|error| format!("open source: {error}"))?;
    let info = player.info().clone();
    let video = info.video.ok_or("source has no video track")?;
    let duration_ns = info.duration_ns.max(1);
    let (start_ns, end_ns) = cfg.trim_range(duration_ns);
    if end_ns <= start_ns {
        return Err("trim range is empty".to_string());
    }
    if start_ns > 0 {
        player.seek(start_ns).map_err(|error| format!("seek source: {error}"))?;
    }
    let fps = if (1.0..=960.0).contains(&video.fps) { video.fps } else { 30.0 };
    let audio = movie.filter(|_| !cfg.mute).and_then(|movie| audio_track(movie, start_ns, end_ns, file_len));

    std::thread::scope(|scope| {
        // Decoding and editing on one side, coding on the other.
        let (made, pictures) = mpsc::sync_channel::<Result<Picture, String>>(2);
        scope.spawn(move || {
            loop {
                let picture = match player.next_video_frame() {
                    Ok(Some(frame)) if frame.pts_ns < start_ns => continue,
                    Ok(Some(frame)) if frame.pts_ns < end_ns => {
                        let (w, h, rgba) = frame.to_rgba_near_unrotated(0);
                        let (w, h, rgba) = process_frame_upright(rgba, w, h, frame.rotation, cfg);
                        let (width, height) = export_size(w, h, cfg.export_edge);
                        let rgba = if (width, height) == (w, h) { rgba } else { fit(&rgba, w, h, width, height) };
                        Ok(Picture {
                            yuv: to_yuv(&rgba, width, height),
                            width,
                            height,
                            at_ns: frame.pts_ns - start_ns,
                            duration_ns: frame.duration_ns,
                        })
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

        let mut next = match pictures.recv() {
            Ok(picture) => Some(picture?),
            Err(_) => return Err("no video frames in the trim range".to_string()),
        };
        let (width, height) = next.as_ref().map(|p| (p.width, p.height)).unwrap_or_default();
        let config = VideoConfig {
            width,
            height,
            qp: 25,
            keyframe_interval: (fps * 2.0).round().max(1.0) as usize,
            fps,
            color: Some([1, 1, 1]),
            threads: 0,
        };
        let mut rate = Rate::new(movie, &config, (video.width * video.height) as usize);
        let mut encoder = VideoEncoder::new(config).map_err(|error| format!("encode: {error}"))?;
        let sets = encoder.parameter_sets();
        let entry = hvc1_entry_from_hvcc(&hvcc(&sets)?, width as u16, height as u16);
        let mut tracks = vec![TrackInfo {
            handler: *b"vide",
            timescale: TIMESCALE,
            sample_entry: entry,
            width: width as u16,
            height: height as u16,
            rotation: 0,
        }];
        let mut copier = None;
        if let Some((selection, info)) = audio {
            tracks.push(info);
            let file = File::open(src).map_err(|error| format!("open source: {error}"))?;
            copier = Some(Copier { file, selection, next: 0, track: 1 });
        }
        let mut writer = File::create(out)
            .and_then(|file| Mp4Writer::new(file, tracks))
            .map_err(failed("create export"))?;
        if let Some(copier) = &copier {
            writer.present(1, copier.selection.presented);
        }
        let span = end_ns - start_ns;
        let ticks = |ns: i64| ((ns as i128 * TIMESCALE as i128 + 500_000_000) / 1_000_000_000) as i64;
        // The first picture also fills the time before it.
        let mut shown = 0;
        while let Some(picture) = next.take() {
            if cancelled() {
                return Err(CANCELLED.to_string());
            }
            if (picture.width, picture.height) != (width, height) {
                return Err("the size of the video changes".to_string());
            }
            next = pictures.recv().ok().transpose()?;
            let end = match &next {
                Some(next) => next.at_ns,
                None if picture.duration_ns > 0 => (picture.at_ns + picture.duration_ns).min(span),
                None => span,
            };
            let duration = (ticks(end) - shown).max(1);
            let frame = encoder.encode(&picture.yuv).map_err(|error| format!("encode: {error}"))?;
            if let Some(qp) = rate.after(frame.nal.len()) {
                encoder.set_qp(qp);
            }
            let mut data = (frame.nal.len() as u32).to_be_bytes().to_vec();
            data.extend(frame.nal);
            let sample = Sample { duration: duration as u32, offset: 0, sync: frame.keyframe };
            writer.sample(0, sample, &data).map_err(failed("write export"))?;
            shown += duration;
            // Every keyframe is a good place for the other track to catch up.
            if let Some(copier) = copier.as_mut().filter(|_| frame.keyframe || next.is_none()) {
                copier.until(if next.is_none() { i64::MAX } else { picture.at_ns + TURN_NS }, &mut writer)?;
            }
            progress((picture.at_ns as i128 * 990 / span as i128) as u32);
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

fn hvcc(sets: &[Vec<u8>; 3]) -> Result<HvcC, String> {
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
        // Rows of blocks can be decoded in parallel.
        parallelism_type: 3,
        num_temporal_layers: 1,
        temporal_id_nested: 1,
        length_size_minus_one: 3,
        arrays: [32, 33, 34].into_iter().zip(sets).map(|(kind, set)| (kind, true, vec![set.clone()])).collect(),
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

fn fit(rgba: &[u8], w: usize, h: usize, width: usize, height: usize) -> Vec<u8> {
    // One column or row less is not worth scaling.
    if width <= w && height <= h && w - width < 2 && h - height < 2 {
        return rgba.chunks_exact(w * 4).take(height).flat_map(|row| &row[..width * 4]).copied().collect();
    }
    scale_rgba(rgba, w, h, width, height)
}

/// BT.709 in limited range, 4:2:0.
fn to_yuv(rgba: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out = vec![0u8; width * height * 3 / 2];
    let (luma, chroma) = out.split_at_mut(width * height);
    let (cb, cr) = chroma.split_at_mut(width * height / 4);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
    let pairs = (height / 2).div_ceil(threads);
    std::thread::scope(|scope| {
        let parts = rgba
            .chunks(pairs * 2 * width * 4)
            .zip(luma.chunks_mut(pairs * 2 * width))
            .zip(cb.chunks_mut(pairs * width / 2))
            .zip(cr.chunks_mut(pairs * width / 2));
        for (((rgba, luma), cb), cr) in parts {
            scope.spawn(move || {
                for (px, y) in rgba.chunks_exact(4).zip(luma) {
                    let [r, g, b] = [px[0] as i32, px[1] as i32, px[2] as i32];
                    *y = ((11966 * r + 40254 * g + 4064 * b + (16 << 16) + (1 << 15)) >> 16) as u8;
                }
                for ((rows, cb), cr) in
                    rgba.chunks_exact(width * 8).zip(cb.chunks_exact_mut(width / 2)).zip(cr.chunks_exact_mut(width / 2))
                {
                    let (top, bottom) = rows.split_at(width * 4);
                    for (((a, b), cb), cr) in top.chunks_exact(8).zip(bottom.chunks_exact(8)).zip(cb).zip(cr) {
                        let sum = |c: usize| a[c] as i32 + a[c + 4] as i32 + b[c] as i32 + b[c + 4] as i32;
                        let (red, green, blue) = (sum(0), sum(1), sum(2));
                        *cb = ((-6596 * red - 22189 * green + 28785 * blue + (128 << 18) + (1 << 17)) >> 18) as u8;
                        *cr = ((28785 * red - 26145 * green - 2640 * blue + (128 << 18) + (1 << 17)) >> 18) as u8;
                    }
                }
            });
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two seconds of H.264 with one keyframe, 160x120, and AAC.
    const CLIP: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/av.mp4");

    fn export(name: &str, cfg: &RenderConfig) -> String {
        let out = std::env::temp_dir().join(format!("oc-export-{name}-{}.mp4", std::process::id()));
        let out = out.to_str().unwrap().to_string();
        export_video(CLIP, &out, cfg, &|_| {}, &|| false).unwrap();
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

    #[test]
    fn a_cut_between_keyframes_copies_the_samples() {
        let source = pictures(CLIP);
        let cfg = RenderConfig { trim_start_ns: 700_000_000, trim_end_ns: 1_500_000_000, ..Default::default() };
        let out = export("cut", &cfg);
        let movie = oc_mp4::open(&out).unwrap();
        assert_eq!(movie.video_track().unwrap().sample_entry.as_ref().unwrap().fourcc, *b"avc1");
        assert!((movie.duration_seconds() - 0.8).abs() < 0.001);
        // Exactly the pictures of that time, without loss.
        let expected: Vec<_> = source.iter().filter(|p| (700_000_000..1_500_000_000).contains(&p.0)).collect();
        let mut cut = pictures(&out);
        // A later picture that another one refers to is in the file, after the end.
        cut.retain(|picture| picture.0 < 800_000_000);
        assert_eq!(cut.len(), expected.len());
        for (a, b) in cut.iter().zip(expected) {
            assert!((a.0 - (b.0 - 700_000_000)).abs() < 100_000, "{} {}", a.0, b.0);
            assert!(a.3 == b.3);
        }
        assert!((audio_frames(&out) as f64 / 44100.0 - 0.8).abs() < 0.03);
        std::fs::remove_file(out).unwrap();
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
    fn colours_survive() {
        for color in [[255, 255, 255], [0, 0, 0], [200, 30, 60], [20, 180, 90], [40, 60, 220]] {
            let rgba: Vec<u8> = [color[0], color[1], color[2], 255].repeat(4);
            let yuv = to_yuv(&rgba, 2, 2);
            let (y, cb, cr) = (yuv[0] as f64 - 16.0, yuv[4] as f64 - 128.0, yuv[5] as f64 - 128.0);
            let y = y * 255.0 / 219.0;
            let back = [
                y + 1.5748 * cr * 255.0 / 224.0,
                y - (0.18732 * cb + 0.46812 * cr) * 255.0 / 224.0,
                y + 1.8556 * cb * 255.0 / 224.0,
            ];
            for (a, b) in back.iter().zip(color) {
                assert!((a - b as f64).abs() < 2.5, "{back:?} {color:?}");
            }
        }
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
