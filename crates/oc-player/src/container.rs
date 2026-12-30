//! Container probing and sample extraction for MP4, Matroska/WebM and WAV.

use std::fs::File;
use std::io::Read;

use oc_media::Color;

use crate::{Error, MediaInfo, Result};

pub struct Mp4Container {
    pub movie: oc_mp4::Movie,
    pub file: Option<File>,
    pub data: Option<Vec<u8>>,
    pub video_table: Vec<(u64, u32)>,
}

impl Mp4Container {
    pub fn read_sample(&mut self, offset: u64, size: u32) -> Result<Vec<u8>> {
        let len = size as usize;
        if let Some(data) = &self.data {
            let start = offset as usize;
            let end = start
                .checked_add(len)
                .filter(|&end| end <= data.len())
                .ok_or_else(|| Error::new(format!("sample at {offset} runs past the end of the file")))?;
            return Ok(data[start..end].to_vec());
        }
        if let Some(file) = &mut self.file {
            return oc_mp4::read_at(file, offset, len).map_err(|error| Error::new(error.to_string()));
        }
        Err(Error::new("MP4 has no backing storage"))
    }
}

pub struct MkvContainer {
    pub movie: oc_mkv::OwnedMovie,
}

pub enum Container {
    Mp4(Mp4Container),
    Mkv(MkvContainer),
    Wav,
}

impl Container {
    pub fn video_sample(&mut self, source_index: usize) -> Result<Vec<u8>> {
        match self {
            Container::Mp4(mp4) => {
                let &(offset, size) = mp4
                    .video_table
                    .get(source_index)
                    .ok_or_else(|| Error::new("video sample index out of range"))?;
                mp4.read_sample(offset, size)
            }
            Container::Mkv(mkv) => mkv
                .movie
                .samples()
                .get(source_index)
                .map(|sample| sample.data.to_vec())
                .ok_or_else(|| Error::new("video sample index out of range")),
            Container::Wav => Err(Error::new("WAV has no video")),
        }
    }
}

/// One video sample in presentation-timing terms, plus the index the
/// container needs to fetch its compressed bytes.
#[derive(Clone, Copy, Debug)]
pub struct VideoSample {
    pub source_index: usize,
    pub pts_ns: i64,
    pub duration_ns: i64,
}

pub struct VideoPlan {
    pub codec_id: &'static str,
    pub config: oc_media::Config,
    pub samples: Vec<VideoSample>,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    /// Clockwise display rotation in degrees (`0`, `90`, `180`, `270`).
    pub rotation: u16,
    /// What the container says about colours.
    pub color: Color,
}

#[derive(Clone, Copy, Debug)]
pub enum AudioCodecKind {
    Aac { config: oc_aac::Config },
    Mp3,
}

pub struct AudioSample {
    pub data: Vec<u8>,
    pub discard_padding_ns: i64,
}

pub struct AudioPlan {
    pub codec: AudioCodecKind,
    pub sample_rate: u32,
    pub channels: usize,
    pub samples: Vec<AudioSample>,
    pub skip_frames: u64,
    pub limit_frames: Option<u64>,
    /// Already decoded PCM for WAV input.
    pub pcm: Option<Vec<f32>>,
}

pub struct Opened {
    pub container: Container,
    pub info: MediaInfo,
    pub video: Option<VideoPlan>,
    pub audio: Option<AudioPlan>,
}

pub fn open_path(path: &str) -> Result<Opened> {
    let mut head = [0u8; 12];
    let read = File::open(path)
        .and_then(|mut file| file.read_exact(&mut head))
        .is_ok();
    if !read {
        return Err(Error::new(format!("cannot read {path}")));
    }
    if &head[4..8] == b"ftyp" {
        let movie = oc_mp4::open(path).map_err(|error| Error::new(error.to_string()))?;
        let file = File::open(path).map_err(|error| Error::new(error.to_string()))?;
        let table = movie
            .tracks
            .iter()
            .find(|track| &track.handler == b"vide")
            .map(|track| track.sample_table())
            .unwrap_or_default();
        let container = Container::Mp4(Mp4Container {
            movie,
            file: Some(file),
            data: None,
            video_table: table,
        });
        return finish(container, "mp4");
    }
    if oc_mkv::is_mkv(&head) {
        let movie =
            oc_mkv::OwnedMovie::open_file(path).map_err(|error| Error::new(error.to_string()))?;
        return finish(Container::Mkv(MkvContainer { movie }), "mkv");
    }
    if &head[0..4] == b"RIFF" && &head[8..12] == b"WAVE" {
        let data = std::fs::read(path).map_err(|error| Error::new(error.to_string()))?;
        return open_wav(data);
    }
    Err(Error::new(format!(
        "{path}: unrecognized container (expected MP4, Matroska/WebM or WAV)"
    )))
}

pub fn open_bytes(data: Vec<u8>) -> Result<Opened> {
    if data.len() >= 12 && &data[4..8] == b"ftyp" {
        let movie = oc_mp4::parse(&data).map_err(|error| Error::new(error.to_string()))?;
        let table = movie
            .tracks
            .iter()
            .find(|track| &track.handler == b"vide")
            .map(|track| track.sample_table())
            .unwrap_or_default();
        let container = Container::Mp4(Mp4Container {
            movie,
            file: None,
            data: Some(data),
            video_table: table,
        });
        return finish(container, "mp4");
    }
    if oc_mkv::is_mkv(&data) {
        let movie =
            oc_mkv::OwnedMovie::open(data).map_err(|error| Error::new(error.to_string()))?;
        return finish(Container::Mkv(MkvContainer { movie }), "mkv");
    }
    if data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == b"WAVE" {
        return open_wav(data);
    }
    Err(Error::new(
        "unrecognized container (expected MP4, Matroska/WebM or WAV)",
    ))
}

fn open_wav(data: Vec<u8>) -> Result<Opened> {
    let wav = oc_wav::Wav::parse(&data).map_err(|error| Error::new(error.to_string()))?;
    let channels = wav.channels as usize;
    let sample_rate = wav.sample_rate;
    let frames = wav.frames() as u64;
    let duration_ns = if sample_rate == 0 {
        0
    } else {
        (frames as u128 * 1_000_000_000 / sample_rate as u128) as i64
    };
    let info = MediaInfo {
        container: "wav".to_string(),
        duration_ns,
        video: None,
        audio: Some(crate::AudioInfo {
            codec: "pcm".to_string(),
            sample_rate,
            channels: wav.channels,
        }),
    };
    let audio = AudioPlan {
        codec: AudioCodecKind::Mp3, // unused for PCM
        sample_rate,
        channels,
        samples: Vec::new(),
        skip_frames: 0,
        limit_frames: None,
        pcm: Some(wav.samples),
    };
    Ok(Opened {
        container: Container::Wav,
        info,
        video: None,
        audio: Some(audio),
    })
}

fn finish(mut container: Container, container_name: &str) -> Result<Opened> {
    let mut video = None;
    let mut audio = None;
    let mut duration_ns = 0i64;
    match &container {
        Container::Mp4(mp4) => {
            if mp4.movie.timescale > 0 {
                duration_ns =
                    (mp4.movie.duration as u128 * 1_000_000_000 / mp4.movie.timescale as u128) as i64;
            }
        }
        Container::Mkv(mkv) => {
            duration_ns = mkv.movie.duration_ns().map(|d| d.round() as i64).unwrap_or(0);
        }
        Container::Wav => {}
    }
    if let Container::Mp4(mp4) = &container {
        if mp4.movie.video_track().is_some_and(|track| &track.handler == b"vide") {
            video = Some(mp4_video_plan(&mp4.movie)?);
        }
        if mp4.movie.audio_track().is_some() {
            audio = Some(mp4_audio_plan(&mut container)?);
        }
    } else if let Container::Mkv(mkv) = &container {
        if mkv.movie.video_track().is_some() {
            video = Some(mkv_video_plan(&mkv.movie)?);
        }
        if mkv.movie.audio_track().is_some() {
            audio = Some(mkv_audio_plan(&mkv.movie)?);
        }
    }
    let info = MediaInfo {
        container: container_name.to_string(),
        duration_ns,
        video: video.as_ref().map(|plan| crate::VideoInfo {
            codec: plan.codec_id.to_string(),
            width: plan.width,
            height: plan.height,
            rotation: plan.rotation,
            fps: plan.fps,
        }),
        audio: audio.as_ref().map(|plan| crate::AudioInfo {
            codec: match plan.codec {
                AudioCodecKind::Aac { .. } => "aac".to_string(),
                AudioCodecKind::Mp3 => {
                    if plan.pcm.is_some() {
                        "pcm".to_string()
                    } else {
                        "mp3".to_string()
                    }
                }
            },
            sample_rate: plan.sample_rate,
            channels: plan.channels as u16,
        }),
    };
    Ok(Opened {
        container,
        info,
        video,
        audio,
    })
}

fn ticks_to_ns(ticks: i64, timescale: u32) -> i64 {
    if timescale == 0 {
        return 0;
    }
    ((ticks as i128 * 1_000_000_000) / timescale as i128) as i64
}

fn ns_to_frames(ns: u64, sample_rate: u32) -> u64 {
    if sample_rate == 0 {
        return 0;
    }
    ((ns as u128 * sample_rate as u128 + 500_000_000) / 1_000_000_000) as u64
}

fn fourcc_name(value: &[u8; 4]) -> String {
    value
        .iter()
        .map(|&b| if b.is_ascii_graphic() { b as char } else { '?' })
        .collect()
}

fn mp4_video_codec(entry: &oc_mp4::hvcc::SampleEntry) -> Result<(&'static str, Vec<u8>)> {
    let (id, extra) = match &entry.fourcc {
        b"hvc1" | b"hev1" => (
            "hevc",
            entry
                .hvc_c
                .as_ref()
                .map(|record| record.to_bytes())
                .unwrap_or_default(),
        ),
        b"avc1" | b"avc3" => ("avc", entry.avc_c.clone().unwrap_or_default()),
        b"av01" => ("av1", entry.av1_c.clone().unwrap_or_default()),
        b"vp09" => ("vp9", entry.vp9_c.clone().unwrap_or_default()),
        b"vp08" => ("vp8", Vec::new()),
        b"vvc1" | b"vvi1" => ("vvc", Vec::new()),
        other => {
            let codec = oc_codecs::find_by_fourcc(oc_media::fourcc(other)).ok_or_else(|| {
                Error::new(format!("unsupported MP4 video sample entry {}", fourcc_name(other)))
            })?;
            return Ok((codec.info().id, Vec::new()));
        }
    };
    Ok((id, extra))
}

fn mp4_video_plan(movie: &oc_mp4::Movie) -> Result<VideoPlan> {
    let track = movie
        .tracks
        .iter()
        .find(|track| &track.handler == b"vide")
        .ok_or_else(|| Error::new("MP4 has no video track"))?;
    let entry = track
        .sample_entry
        .as_ref()
        .ok_or_else(|| Error::new("video track has no sample entry"))?;
    let (codec_id, extradata) = mp4_video_codec(entry)?;
    let codec = oc_codecs::find(codec_id)
        .ok_or_else(|| Error::new(format!("codec {codec_id} is not registered")))?;
    let config = codec.parse_config(&extradata).map_err(Error::new)?;
    let table = track.sample_table();
    let n = table.len().min(track.stsz.len());

    let mut dts = Vec::with_capacity(n);
    let mut deltas = Vec::with_capacity(n);
    let mut ticks: i64 = 0;
    'stts: for &(count, delta) in &track.stts {
        for _ in 0..count {
            if dts.len() >= n {
                break 'stts;
            }
            dts.push(ticks);
            deltas.push(delta);
            ticks += delta as i64;
        }
    }
    while dts.len() < n {
        let delta = deltas.last().copied().unwrap_or(0);
        dts.push(ticks);
        deltas.push(delta);
        ticks += delta as i64;
    }
    let mut offsets = Vec::with_capacity(n);
    'ctts: for &(count, offset) in &track.ctts {
        for _ in 0..count {
            if offsets.len() >= n {
                break 'ctts;
            }
            offsets.push(offset as i64);
        }
    }
    offsets.resize(n, 0);

    let color = entry.colr.map_or(Color::default(), |colr| {
        // The numbers have eight bits everywhere else.
        let number = |value: u16| value.try_into().unwrap_or(Color::UNSPECIFIED);
        Color {
            primaries: number(colr.primaries),
            transfer: number(colr.transfer),
            matrix: number(colr.matrix),
            full_range: colr.full_range,
        }
    });
    let shift = track
        .edit_list
        .iter()
        .find(|edit| edit.media_time >= 0)
        .map(|edit| edit.media_time)
        .unwrap_or(0);
    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        let raw = dts[i] + offsets[i] - shift;
        samples.push(VideoSample {
            source_index: i,
            pts_ns: ticks_to_ns(raw, track.timescale),
            duration_ns: ticks_to_ns(deltas[i] as i64, track.timescale),
        });
    }
    Ok(VideoPlan {
        codec_id: codec.info().id,
        config,
        samples,
        width: entry.width as u32,
        height: entry.height as u32,
        fps: track.fps(),
        rotation: track.rotation,
        color,
    })
}

fn mp4_audio_plan(container: &mut Container) -> Result<AudioPlan> {
    let Container::Mp4(mp4) = container else {
        return Err(Error::new("not an MP4 container"));
    };
    let movie_timescale = mp4.movie.timescale;
    let track_clone = mp4
        .movie
        .audio_track()
        .ok_or_else(|| Error::new("MP4 has no audio track"))?
        .clone();
    let entry = track_clone
        .sample_entry
        .as_ref()
        .ok_or_else(|| Error::new("audio track has no sample entry"))?;
    let oti = entry.object_type_indication();
    let is_mp3 = matches!(&entry.fourcc, b".mp3" | b"mp3 ")
        || matches!(oti, Some(0x69) | Some(0x6b));
    let table = track_clone.sample_table();
    let mut samples = Vec::with_capacity(table.len());
    for (offset, size) in table {
        let data = mp4.read_sample(offset, size)?;
        samples.push(AudioSample {
            data,
            discard_padding_ns: 0,
        });
    }
    let (codec, sample_rate, channels) = if is_mp3 {
        let first = samples
            .first()
            .ok_or_else(|| Error::new("MP3 track has no samples"))?;
        let header = oc_mp3::header::FrameHeader::parse(&first.data)
            .or_else(|| oc_mp3::next_frame(&first.data, 0).map(|frame| frame.header))
            .ok_or_else(|| Error::new("cannot parse the first MP3 frame header"))?;
        (AudioCodecKind::Mp3, header.sample_rate, header.channels)
    } else {
        let asc = entry
            .audio_specific_config()
            .ok_or_else(|| Error::new("audio sample entry has no AudioSpecificConfig"))?;
        let config = oc_aac::parse_audio_specific_config(asc)
            .map_err(|error| Error::new(error.to_string()))?;
        (
            AudioCodecKind::Aac { config },
            config.sample_rate,
            config.channels,
        )
    };
    let skip_frames;
    let mut limit_frames = None;
    if let Some(edit) = track_clone.edit_list.iter().find(|edit| edit.media_time >= 0) {
        skip_frames = if track_clone.timescale > 0 {
            ((edit.media_time.max(0) as u128 * sample_rate as u128
                + track_clone.timescale as u128 / 2)
                / track_clone.timescale as u128) as u64
        } else {
            edit.media_time.max(0) as u64
        };
        if edit.segment_duration > 0 && movie_timescale > 0 && track_clone.timescale > 0 {
            let frames = (edit.segment_duration as u128 * track_clone.timescale as u128
                + movie_timescale as u128 / 2)
                / movie_timescale as u128;
            limit_frames = Some(frames as u64);
        }
    } else {
        skip_frames = track_clone
            .ctts
            .first()
            .map(|&(count, offset)| {
                if count > 0 && offset > 0 {
                    offset as u64
                } else {
                    0
                }
            })
            .unwrap_or(0);
        limit_frames = Some(track_clone.presented_duration());
    }
    Ok(AudioPlan {
        codec,
        sample_rate,
        channels,
        samples,
        skip_frames,
        limit_frames,
        pcm: None,
    })
}

fn mkv_video_codec_id(codec_id: &str) -> Result<&'static str> {
    match codec_id {
        "V_MPEGH/ISO/HEVC" => Ok("hevc"),
        "V_MPEG4/ISO/AVC" => Ok("avc"),
        "V_AV1" => Ok("av1"),
        "V_VP9" => Ok("vp9"),
        "V_VP8" => Ok("vp8"),
        "V_MPEGI/ISO/VVC" | "V_VVC" => Ok("vvc"),
        other => Err(Error::new(format!("unsupported Matroska video codec {other}"))),
    }
}

fn mkv_video_plan(movie: &oc_mkv::OwnedMovie) -> Result<VideoPlan> {
    let track = movie
        .video_track()
        .ok_or_else(|| Error::new("Matroska has no video track"))?;
    let tix = movie
        .track_index(track.number)
        .ok_or_else(|| Error::new("video track missing from track list"))?;
    let codec_id = mkv_video_codec_id(&track.codec_id)?;
    let codec = oc_codecs::find(codec_id)
        .ok_or_else(|| Error::new(format!("codec {codec_id} is not registered")))?;
    let config = codec
        .parse_config(track.codec_private)
        .map_err(Error::new)?;
    let [primaries, transfer, matrix] = track.color;
    let color = Color {
        primaries,
        transfer,
        matrix,
        full_range: track.full_range,
    };
    let default_duration = track.default_duration_ns as i64;
    let mut samples = Vec::new();
    for (index, sample) in movie.samples().iter().enumerate() {
        if sample.track != tix {
            continue;
        }
        let duration = sample
            .duration_ns
            .map(|value| value as i64)
            .filter(|&value| value > 0)
            .unwrap_or(default_duration);
        samples.push(VideoSample {
            source_index: index,
            pts_ns: sample.pts_ns,
            duration_ns: duration,
        });
    }
    let fps = if track.default_duration_ns > 0 {
        1_000_000_000.0 / track.default_duration_ns as f64
    } else {
        0.0
    };
    Ok(VideoPlan {
        codec_id: codec.info().id,
        config,
        samples,
        width: track.width,
        height: track.height,
        fps,
        rotation: 0,
        color,
    })
}

fn mkv_audio_plan(movie: &oc_mkv::OwnedMovie) -> Result<AudioPlan> {
    let track = movie
        .audio_track()
        .ok_or_else(|| Error::new("Matroska has no audio track"))?;
    let tix = movie
        .track_index(track.number)
        .ok_or_else(|| Error::new("audio track missing from track list"))?;
    let mut samples = Vec::new();
    for sample in movie.samples().iter().filter(|sample| sample.track == tix) {
        samples.push(AudioSample {
            data: sample.data.to_vec(),
            discard_padding_ns: sample.discard_padding_ns,
        });
    }
    let (codec, sample_rate, channels) = match track.codec_id.as_str() {
        "A_AAC" => {
            let config = oc_aac::parse_audio_specific_config(track.codec_private)
                .map_err(|error| Error::new(error.to_string()))?;
            (
                AudioCodecKind::Aac { config },
                config.sample_rate,
                config.channels,
            )
        }
        "A_MPEG/L3" => {
            let first = samples
                .first()
                .ok_or_else(|| Error::new("MP3 track has no samples"))?;
            let header = oc_mp3::header::FrameHeader::parse(&first.data)
                .or_else(|| oc_mp3::next_frame(&first.data, 0).map(|frame| frame.header))
                .ok_or_else(|| Error::new("cannot parse the first MP3 frame header"))?;
            (AudioCodecKind::Mp3, header.sample_rate, header.channels)
        }
        other => {
            return Err(Error::new(format!(
                "unsupported Matroska audio codec {other}"
            )))
        }
    };
    let skip_frames = ns_to_frames(track.codec_delay_ns, sample_rate);
    Ok(AudioPlan {
        codec,
        sample_rate,
        channels,
        samples,
        skip_frames,
        limit_frames: None,
        pcm: None,
    })
}
