//! Container probing and sample extraction for MP4, Matroska/WebM and WAV.

use std::fs::File;
use std::io::{Read, Seek};

use oc_media::Color;

use crate::{Error, MediaInfo, Result};

/// The most samples of a track that are played: a day of sound, or of video with
/// fifty pictures a second. Compressed tracks do not have more, and a few bytes can
/// claim any number.
const MAX_SAMPLES: usize = 4_500_000;

/// [`oc_mp4::Track::sample_table`] of a track with no more than that.
fn sample_table(track: &oc_mp4::Track) -> Result<Vec<(u64, u32)>> {
    match track.stsz.len() {
        0..=MAX_SAMPLES => Ok(track.sample_table()),
        _ => Err(Error::new(format!("a track has more than {MAX_SAMPLES} samples"))),
    }
}

pub struct Mp4Container {
    pub movie: oc_mp4::Movie,
    data: Mp4Data,
    video_table: Vec<(u64, u32)>,
    audio_table: Vec<(u64, u32)>,
}

enum Mp4Data {
    File(File),
    Bytes(Vec<u8>),
}

impl Mp4Container {
    fn new(movie: oc_mp4::Movie, data: Mp4Data) -> Self {
        let video = movie.tracks.iter().find(|track| &track.handler == b"vide");
        let video_table = video.and_then(|track| sample_table(track).ok()).unwrap_or_default();
        Mp4Container { movie, data, video_table, audio_table: Vec::new() }
    }

    fn read_sample(&mut self, (offset, size): (u64, u32)) -> Result<Vec<u8>> {
        let len = size as usize;
        match &mut self.data {
            Mp4Data::Bytes(data) => usize::try_from(offset)
                .ok()
                .and_then(|start| data.get(start..start.checked_add(len)?))
                .map(<[u8]>::to_vec)
                .ok_or_else(|| Error::new(format!("sample at {offset} runs past the end of the file"))),
            Mp4Data::File(file) => Ok(oc_mp4::read_at(file, offset, len)?),
        }
    }
}

/// Where compressed samples are read from, each when it is needed.
pub enum Container {
    Mp4(Mp4Container),
    Mkv(oc_mkv::IndexedMovie),
    Wav,
}

impl Container {
    pub fn video_sample(&mut self, source_index: usize) -> Result<Vec<u8>> {
        match self {
            Container::Mp4(mp4) => {
                let place = mp4.video_table.get(source_index).copied();
                mp4.read_sample(place.ok_or_else(|| Error::new("video sample index out of range"))?)
            }
            Container::Mkv(movie) => Ok(movie.read(source_index)?),
            Container::Wav => Err(Error::new("WAV has no video")),
        }
    }

    pub fn audio_sample(&mut self, source_index: usize) -> Result<Vec<u8>> {
        match self {
            Container::Mp4(mp4) => {
                let place = mp4.audio_table.get(source_index).copied();
                mp4.read_sample(place.ok_or_else(|| Error::new("audio sample index out of range"))?)
            }
            Container::Mkv(movie) => Ok(movie.read(source_index)?),
            Container::Wav => Err(Error::new("WAV has no compressed audio")),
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
    Alac { config: oc_alac::Config },
    Mp3,
}

/// One audio sample, a packet with one or a few frames of the codec.
#[derive(Clone, Copy, Debug)]
pub struct AudioSample {
    pub source_index: usize,
    /// When it starts, on a clock that need not start at 0.
    pub time_ns: i64,
    pub size: usize,
    pub discard_padding_ns: i64,
}

pub struct AudioPlan {
    pub codec: AudioCodecKind,
    pub sample_rate: u32,
    pub channels: usize,
    /// What a packet decodes to, if it has one frame of the codec.
    pub frames_per_sample: u32,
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
    /// Why there is no audio although the file has some.
    pub audio_problem: Option<String>,
}

pub fn open_path(path: &str) -> Result<Opened> {
    let file = File::open(path).map_err(|error| Error::new(format!("cannot read {path}: {error}")))?;
    open_file(file).map_err(|error| Error::new(format!("{path}: {error}")))
}

pub fn open_file(mut file: File) -> Result<Opened> {
    let mut head = Vec::new();
    file.rewind()?;
    file.by_ref().take(12).read_to_end(&mut head)?;
    match Kind::of(&head)? {
        Kind::Mp4 => {
            let movie = oc_mp4::open_file(&mut file)?;
            finish(Container::Mp4(Mp4Container::new(movie, Mp4Data::File(file))), "mp4")
        }
        Kind::Mkv => finish(Container::Mkv(oc_mkv::IndexedMovie::open_file(file)?), "mkv"),
        Kind::Wav => {
            let mut data = Vec::new();
            file.rewind()?;
            file.read_to_end(&mut data)?;
            open_wav(data)
        }
    }
}

pub fn open_bytes(data: Vec<u8>) -> Result<Opened> {
    match Kind::of(&data)? {
        Kind::Mp4 => {
            let movie = oc_mp4::parse(&data)?;
            finish(Container::Mp4(Mp4Container::new(movie, Mp4Data::Bytes(data))), "mp4")
        }
        Kind::Mkv => finish(Container::Mkv(oc_mkv::IndexedMovie::open_bytes(data)?), "mkv"),
        Kind::Wav => open_wav(data),
    }
}

enum Kind {
    Mp4,
    Mkv,
    Wav,
}

impl Kind {
    /// By the first twelve bytes of the file.
    fn of(head: &[u8]) -> Result<Kind> {
        // QuickTime files can do without the first.
        if let Some(b"ftyp" | b"moov" | b"mdat" | b"wide" | b"free" | b"skip") = head.get(4..8) {
            return Ok(Kind::Mp4);
        }
        match head {
            [b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'A', b'V', b'E', ..] => Ok(Kind::Wav),
            head if oc_mkv::is_mkv(head) => Ok(Kind::Mkv),
            _ => Err(Error::new("unrecognized container (expected MP4, Matroska/WebM or WAV)")),
        }
    }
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
        frames_per_sample: 1,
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
        audio_problem: None,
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
            duration_ns = mkv.duration_ns().map(|d| d.round() as i64).unwrap_or(0);
        }
        Container::Wav => {}
    }
    let audio_plans = match &mut container {
        Container::Mp4(mp4) => {
            if mp4.movie.video_track().is_some_and(|track| &track.handler == b"vide") {
                video = Some(mp4_video_plan(&mp4.movie)?);
            }
            mp4_audio(mp4)
        }
        Container::Mkv(mkv) => {
            if mkv.video_track().is_some() {
                video = Some(mkv_video_plan(mkv)?);
            }
            mkv_audio(mkv)
        }
        Container::Wav => Ok(None),
    };
    // A video without sound is better than none.
    let mut audio_problem = None;
    match audio_plans {
        Ok(plan) => audio = plan,
        Err(error) if video.is_none() => return Err(error),
        Err(error) => audio_problem = Some(error.0),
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
            transfer: plan.color.transfer,
        }),
        audio: audio.as_ref().map(|plan| crate::AudioInfo {
            codec: match plan.codec {
                AudioCodecKind::Aac { .. } => "aac".to_string(),
                AudioCodecKind::Alac { .. } => "alac".to_string(),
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
        audio_problem,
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
    let table = sample_table(track)?;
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

/// The first audio track that can be decoded, or why the first one cannot.
/// Phones may write a second one, for loudspeakers all around.
fn mp4_audio(mp4: &mut Mp4Container) -> Result<Option<AudioPlan>> {
    let mut problem = None;
    let is_audio = |track: &oc_mp4::Track| &track.handler == b"soun";
    let tracks = 0..mp4.movie.tracks.len();
    for index in tracks.filter(|&index| is_audio(&mp4.movie.tracks[index])).collect::<Vec<_>>() {
        match mp4_audio_plan(mp4, index) {
            Ok(plan) => return Ok(Some(plan)),
            Err(error) => problem = problem.or(Some(error)),
        }
    }
    problem.map_or(Ok(None), Err)
}

fn mp4_audio_plan(mp4: &mut Mp4Container, index: usize) -> Result<AudioPlan> {
    let track = &mp4.movie.tracks[index];
    let entry = track
        .sample_entry
        .as_ref()
        .ok_or_else(|| Error::new("audio track has no sample entry"))?;
    let oti = entry.object_type_indication();
    let is_mp3 = matches!(&entry.fourcc, b".mp3" | b"mp3 ")
        || matches!(oti, Some(0x69) | Some(0x6b));
    let described = match entry.audio_specific_config() {
        _ if is_mp3 => None,
        _ if &entry.fourcc == b"alac" => Some(AudioFormat::alac(entry.alac_cookie.as_deref())?),
        Some(asc) => Some(AudioFormat::aac(oc_aac::parse_core_config(asc).map_err(audio_error)?)?),
        None => {
            let name = fourcc_name(&entry.fourcc);
            return Err(Error::new(format!("unsupported MP4 audio sample entry {name}")));
        }
    };
    let table = sample_table(track)?;
    let first = match table.first() {
        Some(&place) if is_mp3 => mp4.read_sample(place)?,
        _ => Vec::new(),
    };
    let format = described.map_or_else(|| AudioFormat::mp3(&first), Ok)?;
    let rate = format.sample_rate;

    let track = &mp4.movie.tracks[index];
    let durations = track.stts.iter().flat_map(|&(count, delta)| (0..count).map(move |_| delta));
    let mut ticks = 0;
    let samples = table
        .iter()
        .zip(durations.chain(std::iter::repeat(0)))
        .enumerate()
        .map(|(source_index, (&(_, size), delta))| {
            let time_ns = ticks_to_ns(ticks, track.timescale);
            ticks += i64::from(delta);
            AudioSample { source_index, time_ns, size: size as usize, discard_padding_ns: 0 }
        })
        .collect();
    let edit = track.edit_list.iter().find(|edit| edit.media_time >= 0);
    let (skip_frames, limit_frames) = match edit {
        Some(edit) => {
            let limit = ticks_to_frames(edit.segment_duration, mp4.movie.timescale, rate);
            let skip = ticks_to_frames(edit.media_time.max(0) as u64, track.timescale, rate);
            (skip, Some(limit).filter(|&limit| limit > 0))
        }
        None => {
            let first = track.ctts.first().filter(|&&(count, offset)| count > 0 && offset > 0);
            let skip = first.map_or(0, |&(_, offset)| offset as u64);
            let limit = ticks_to_frames(track.presented_duration(), track.timescale, rate);
            (ticks_to_frames(skip, track.timescale, rate), Some(limit))
        }
    };
    mp4.audio_table = table;
    Ok(format.plan(samples, skip_frames, limit_frames))
}

fn ticks_to_frames(ticks: u64, timescale: u32, sample_rate: u32) -> u64 {
    match u128::from(timescale) {
        0 => ticks,
        scale => ((u128::from(ticks) * u128::from(sample_rate) + scale / 2) / scale) as u64,
    }
}

fn audio_error(error: oc_aac::Error) -> Error {
    Error::new(error.to_string())
}

/// What the compressed audio is, by its description or its first packet.
struct AudioFormat {
    codec: AudioCodecKind,
    sample_rate: u32,
    channels: usize,
    frames_per_sample: u32,
}

impl AudioFormat {
    fn aac(config: oc_aac::Config) -> Result<Self> {
        // Else playback would fail, not just the sound.
        oc_aac::Decoder::new_core(config).map_err(audio_error)?;
        Ok(AudioFormat {
            codec: AudioCodecKind::Aac { config },
            sample_rate: config.sample_rate,
            channels: config.channels,
            frames_per_sample: 1024,
        })
    }

    fn alac(cookie: Option<&[u8]>) -> Result<Self> {
        let cookie = cookie.ok_or_else(|| Error::new("the ALAC track has no cookie"))?;
        let config = oc_alac::Config::parse(cookie).map_err(|e| Error::new(format!("ALAC cookie: {e}")))?;
        if config.sample_rate == 0 {
            return Err(Error::new("the sound has a sample rate of 0"));
        }
        Ok(AudioFormat {
            codec: AudioCodecKind::Alac { config },
            sample_rate: config.sample_rate,
            channels: config.channels,
            frames_per_sample: config.frame_length,
        })
    }

    fn mp3(first: &[u8]) -> Result<Self> {
        let header = oc_mp3::header::FrameHeader::parse(first)
            .or_else(|| oc_mp3::next_frame(first, 0).map(|frame| frame.header))
            .ok_or_else(|| Error::new("cannot parse the first MP3 frame header"))?;
        Ok(AudioFormat {
            codec: AudioCodecKind::Mp3,
            sample_rate: header.sample_rate,
            channels: header.channels,
            frames_per_sample: header.samples_per_frame as u32,
        })
    }

    fn plan(self, samples: Vec<AudioSample>, skip: u64, limit: Option<u64>) -> AudioPlan {
        AudioPlan {
            codec: self.codec,
            sample_rate: self.sample_rate,
            channels: self.channels,
            frames_per_sample: self.frames_per_sample,
            samples,
            skip_frames: skip,
            limit_frames: limit,
            pcm: None,
        }
    }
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

fn mkv_video_plan(movie: &oc_mkv::IndexedMovie) -> Result<VideoPlan> {
    let track = movie
        .video_track()
        .ok_or_else(|| Error::new("Matroska has no video track"))?;
    let tix = movie
        .track_index(track.number)
        .ok_or_else(|| Error::new("video track missing from track list"))?;
    // Else every picture would be lost, and nobody knew why.
    movie.frame_decoder(tix)?;
    let codec_id = mkv_video_codec_id(&track.codec_id)?;
    let codec = oc_codecs::find(codec_id)
        .ok_or_else(|| Error::new(format!("codec {codec_id} is not registered")))?;
    let config = codec
        .parse_config(&track.codec_private)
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
    for (index, sample) in movie.places().iter().enumerate() {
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

fn mkv_audio(movie: &mut oc_mkv::IndexedMovie) -> Result<Option<AudioPlan>> {
    let tracks = movie.tracks().iter().enumerate();
    let mut tracks: Vec<(bool, usize)> = tracks
        .filter(|(_, track)| track.kind == oc_mkv::TrackKind::Audio)
        .map(|(index, track)| (!track.enabled, index))
        .collect();
    tracks.sort_unstable();
    let mut problem = None;
    for (_, index) in tracks {
        match mkv_audio_plan(movie, index) {
            Ok(plan) => return Ok(Some(plan)),
            Err(error) => problem = problem.or(Some(error)),
        }
    }
    problem.map_or(Ok(None), Err)
}

fn mkv_audio_plan(movie: &mut oc_mkv::IndexedMovie, index: usize) -> Result<AudioPlan> {
    let samples: Vec<AudioSample> = movie
        .places()
        .iter()
        .enumerate()
        .filter(|(_, place)| place.track == index)
        .map(|(source_index, place)| AudioSample {
            source_index,
            time_ns: place.pts_ns,
            size: place.size,
            discard_padding_ns: place.discard_padding_ns,
        })
        .collect();
    movie.frame_decoder(index)?;
    let track = &movie.tracks()[index];
    let delay_ns = track.codec_delay_ns;
    let format = match track.codec_id.as_str() {
        "A_AAC" => {
            let config = oc_aac::parse_core_config(&track.codec_private);
            AudioFormat::aac(config.map_err(audio_error)?)?
        }
        "A_ALAC" => AudioFormat::alac(Some(&track.codec_private))?,
        "A_MPEG/L3" => {
            let first = samples.first().ok_or_else(|| Error::new("MP3 track has no samples"))?;
            AudioFormat::mp3(&movie.read(first.source_index)?)?
        }
        other => return Err(Error::new(format!("unsupported Matroska audio codec {other}"))),
    };
    let skip = ns_to_frames(delay_ns, format.sample_rate);
    Ok(format.plan(samples, skip, None))
}
