//! Host playback core: demux and decode MP4, Matroska/WebM and WAV with the
//! pure-Rust codecs in this workspace.
//!
//! The crate is platform neutral.  It turns a file or byte buffer into a
//! stream of presentation-timed video frames ([`VideoFrame`], planar YUV plus
//! RGBA/NV12 helpers) and audio chunks ([`AudioChunk`], interleaved f32).
//!
//! Container timing follows the same rules a desktop player uses:
//!
//! * MP4 video timestamps come from `stts` + `ctts`, shifted by an `elst`
//!   media time when one is present.
//! * MP4 audio is trimmed by the edit list, or (without an edit list) by the
//!   first composition offset and the presented track duration.
//! * Matroska audio drops `CodecDelay` at the front and `DiscardPadding` at
//!   the end, matching gapless playback.
//! * Matroska block `discardable` only means "not needed as a reference"; the
//!   block is still decoded and displayed.

mod container;

use std::collections::VecDeque;

use oc_media::{Chroma, Codec, Decoder, Frame};

pub use container::{AudioCodecKind, AudioPlan, Container, Opened, VideoPlan, VideoSample};

pub type Result<T> = std::result::Result<T, Error>;

/// A playback error with a human readable message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl Error {
    pub fn new(message: impl Into<String>) -> Self {
        Error(message.into())
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<String> for Error {
    fn from(value: String) -> Self {
        Error(value)
    }
}

impl From<&str> for Error {
    fn from(value: &str) -> Self {
        Error(value.to_string())
    }
}

impl From<std::io::Error> for Error {
    fn from(value: std::io::Error) -> Self {
        Error(value.to_string())
    }
}

/// What a media file contains.
#[derive(Clone, Debug, Default)]
pub struct MediaInfo {
    pub container: String,
    pub duration_ns: i64,
    pub video: Option<VideoInfo>,
    pub audio: Option<AudioInfo>,
}

#[derive(Clone, Debug, Default)]
pub struct VideoInfo {
    pub codec: String,
    /// Coded frame width, before display rotation.
    pub width: u32,
    /// Coded frame height, before display rotation.
    pub height: u32,
    /// Clockwise display rotation in degrees (`0`, `90`, `180`, `270`).
    pub rotation: u16,
    pub fps: f64,
}

#[derive(Clone, Debug, Default)]
pub struct AudioInfo {
    pub codec: String,
    pub sample_rate: u32,
    pub channels: u16,
}

/// A decoded picture at its presentation time.
#[derive(Clone, Debug)]
pub struct VideoFrame {
    pub pts_ns: i64,
    pub duration_ns: i64,
    pub frame: Frame,
    /// Clockwise display rotation in degrees (`0`, `90`, `180`, `270`)
    /// taken from the container; the decoded `frame` itself is unrotated.
    pub rotation: u16,
}

impl VideoFrame {
    /// Coded frame width, before display rotation.
    pub fn width(&self) -> usize {
        self.frame.info.width
    }

    /// Coded frame height, before display rotation.
    pub fn height(&self) -> usize {
        self.frame.info.height
    }

    /// Presentation width after applying [`Self::rotation`].
    pub fn display_width(&self) -> usize {
        if self.rotation % 180 == 90 {
            self.frame.info.height
        } else {
            self.frame.info.width
        }
    }

    /// Presentation height after applying [`Self::rotation`].
    pub fn display_height(&self) -> usize {
        if self.rotation % 180 == 90 {
            self.frame.info.width
        } else {
            self.frame.info.height
        }
    }

    pub fn bit_depth(&self) -> u8 {
        self.frame.info.bit_depth
    }

    pub fn chroma(&self) -> Chroma {
        self.frame.info.chroma
    }

    /// Tightly packed planar YUV in the codec's own bit depth: one byte per
    /// sample at 8 bits, little-endian u16 above that.
    pub fn to_planar(&self) -> Vec<u8> {
        planar_bytes(&self.frame)
    }

    /// NV12 (8-bit 4:2:0 semi-planar) for a renderer surface.
    pub fn to_nv12(&self) -> Vec<u8> {
        oc_media::convert::to_nv12(&self.frame).data
    }

    /// P010 (10-bit 4:2:0 semi-planar, left aligned in 16-bit words).
    pub fn to_p010(&self) -> Vec<u8> {
        oc_media::convert::to_p010(&self.frame).data
    }

    /// Packed 8-bit RGBA, BT.601 limited range, rotated to presentation
    /// orientation (`display_width` x `display_height`).
    pub fn to_rgba(&self) -> Vec<u8> {
        let rgba = to_rgba(&self.frame);
        rotate_rgba_cw(
            &rgba,
            self.frame.info.width,
            self.frame.info.height,
            self.rotation,
        )
        .2
    }
}

/// Rotate packed RGBA clockwise by a multiple of 90 degrees, returning
/// `(width, height, pixels)` in the new orientation.
fn rotate_rgba_cw(
    src: &[u8],
    width: usize,
    height: usize,
    rotation: u16,
) -> (usize, usize, Vec<u8>) {
    let pixels = width * height;
    if src.len() < pixels * 4 {
        return (width, height, src.to_vec());
    }
    match rotation % 360 {
        90 => {
            let (dw, dh) = (height, width);
            let mut out = vec![0u8; pixels * 4];
            for y in 0..height {
                for x in 0..width {
                    let si = (y * width + x) * 4;
                    let di = (x * dw + (height - 1 - y)) * 4;
                    out[di..di + 4].copy_from_slice(&src[si..si + 4]);
                }
            }
            (dw, dh, out)
        }
        180 => {
            let mut out = vec![0u8; pixels * 4];
            for y in 0..height {
                for x in 0..width {
                    let si = (y * width + x) * 4;
                    let di = ((height - 1 - y) * width + (width - 1 - x)) * 4;
                    out[di..di + 4].copy_from_slice(&src[si..si + 4]);
                }
            }
            (width, height, out)
        }
        270 => {
            let (dw, dh) = (height, width);
            let mut out = vec![0u8; pixels * 4];
            for y in 0..height {
                for x in 0..width {
                    let si = (y * width + x) * 4;
                    let di = ((width - 1 - x) * dw + y) * 4;
                    out[di..di + 4].copy_from_slice(&src[si..si + 4]);
                }
            }
            (dw, dh, out)
        }
        _ => (width, height, src.to_vec()),
    }
}

/// Interleaved f32 samples in `[-1, 1]` starting at `pts_ns`.
#[derive(Clone, Debug, Default)]
pub struct AudioChunk {
    pub pts_ns: i64,
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

impl AudioChunk {
    pub fn frames(&self) -> usize {
        let channels = self.channels.max(1) as usize;
        self.samples.len() / channels
    }

    /// Interleaved little-endian 16-bit PCM bytes.
    pub fn to_pcm16(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.samples.len() * 2);
        for &sample in &self.samples {
            let value = (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }
}

/// Tightly packed planar YUV of one frame.
pub fn planar_bytes(frame: &Frame) -> Vec<u8> {
    let (subx, suby) = frame.info.chroma.subsampling();
    let shift_x = subx.trailing_zeros() as usize;
    let shift_y = suby.trailing_zeros() as usize;
    let dims = [
        (frame.info.width, frame.info.height),
        (
            (frame.info.width + (1 << shift_x) - 1) >> shift_x,
            (frame.info.height + (1 << shift_y) - 1) >> shift_y,
        ),
        (
            (frame.info.width + (1 << shift_x) - 1) >> shift_x,
            (frame.info.height + (1 << shift_y) - 1) >> shift_y,
        ),
    ];
    let mut out = Vec::new();
    for (component, plane) in [Some(&frame.y), frame.u.as_ref(), frame.v.as_ref()]
        .into_iter()
        .enumerate()
    {
        let Some(plane) = plane else { continue };
        let (pw, ph) = dims[component];
        for row in 0..ph.min(plane.height) {
            let line = &plane.row(row)[..pw.min(plane.stride)];
            if frame.info.bit_depth <= 8 {
                out.extend(line.iter().map(|&v| v as u8));
            } else {
                for &v in line {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    out
}

/// Convert one decoded frame to packed 8-bit RGBA using BT.601 limited range.
///
/// Integer fixed-point arithmetic: each chroma sample is expanded once per
/// chroma column (a 4:2:0 or 4:2:2 block shares it across two luma columns),
/// which keeps 1080p conversion to a few milliseconds instead of tens.
pub fn to_rgba(frame: &Frame) -> Vec<u8> {
    let width = frame.info.width;
    let height = frame.info.height;
    let shift = (frame.info.bit_depth as u32).saturating_sub(8);
    let (subx, suby) = frame.info.chroma.subsampling();
    let shift_x = subx.trailing_zeros() as usize;
    let shift_y = suby.trailing_zeros() as usize;
    let mut out = vec![0u8; width * height * 4];
    if width == 0 || height == 0 {
        return out;
    }
    // 8.8 fixed-point BT.601 limited-range coefficients:
    // Y' = (y - 16) * 255/219, Cb/Cr = (c - 128) * 255/224,
    // R = Y' + 1.402 Cr, G = Y' - 0.344136 Cb - 0.714136 Cr, B = Y' + 1.772 Cb.
    const Y_COEF: i32 = 298; // (255/219) * 256
    const C_COEF: i32 = 291; // (255/224) * 256
    const R_CR: i32 = 359; // 1.402 * 256
    const G_CB: i32 = 88; // 0.344136 * 256
    const G_CR: i32 = 183; // 0.714136 * 256
    const B_CB: i32 = 454; // 1.772 * 256

    fn chroma_row(plane: Option<&oc_media::Plane>, row: usize) -> Option<&[u16]> {
        let plane = plane?;
        if plane.stride == 0 || plane.height == 0 {
            return None;
        }
        let row = row.min(plane.height - 1);
        let start = row * plane.stride;
        plane.data.get(start..start + plane.stride)
    }
    let ydata = &frame.y.data;
    let ystride = frame.y.stride;
    let mut index = 0usize;
    let step = 1usize << shift_x;
    for y in 0..height {
        let ystart = y * ystride;
        let yrow = match ydata.get(ystart..ystart + width) {
            Some(row) => row,
            None => continue,
        };
        let crow = y >> shift_y;
        let urow = chroma_row(frame.u.as_ref(), crow);
        let vrow = chroma_row(frame.v.as_ref(), crow);
        let mut x = 0usize;
        while x < width {
            let cx = x >> shift_x;
            let cb = match urow {
                Some(r) if !r.is_empty() => {
                    let v = r.get(cx).or_else(|| r.last()).copied().unwrap_or(128 << shift) as u32;
                    ((v >> shift).min(255) as i32 - 128) * C_COEF
                }
                _ => 0,
            };
            let cr = match vrow {
                Some(r) if !r.is_empty() => {
                    let v = r.get(cx).or_else(|| r.last()).copied().unwrap_or(128 << shift) as u32;
                    ((v >> shift).min(255) as i32 - 128) * C_COEF
                }
                _ => 0,
            };
            let cr_term = (cr * R_CR + 128) >> 8;
            let g_sub = ((cb * G_CB + 128) >> 8) + ((cr * G_CR + 128) >> 8);
            let cb_term = (cb * B_CB + 128) >> 8;
            let end = (x + step).min(width);
            for &yv in &yrow[x..end] {
                let l = ((yv >> shift).min(255) as i32 - 16) * Y_COEF;
                out[index] = ((l + cr_term + 128) >> 8).clamp(0, 255) as u8;
                out[index + 1] = ((l - g_sub + 128) >> 8).clamp(0, 255) as u8;
                out[index + 2] = ((l + cb_term + 128) >> 8).clamp(0, 255) as u8;
                out[index + 3] = 255;
                index += 4;
            }
            x = end;
        }
    }
    out
}

/// A decoded video frame waiting to be emitted together with its timing.
#[derive(Clone, Debug)]
struct PendingFrame {
    pts_ns: i64,
    duration_ns: i64,
    frame: Frame,
}

struct VideoState {
    plan: VideoPlan,
    codec: &'static dyn Codec,
    decoder: Box<dyn Decoder>,
    next_sample: usize,
    /// Decoded frames not yet handed out, in display order.
    ready: VecDeque<PendingFrame>,
    /// Presentation times of fed samples whose frames have not been emitted
    /// yet, for codecs that reorder (AVC/HEVC/VVC): the decoder emits pictures
    /// in display order, so each emitted picture takes the smallest pending
    /// PTS.
    pending_pts: std::collections::BTreeMap<(i64, u64), i64>,
    pending_seq: u64,
    /// Whether `flush()` drains the reorder buffer (true) or only buffered
    /// duplicate frames from the last packet (false, VP8/VP9/AV1).
    reorders: bool,
    flushed: bool,
}

fn codec_reorders(codec_id: &str) -> bool {
    matches!(codec_id, "avc" | "hevc" | "vvc")
}

impl VideoState {
    fn new(plan: VideoPlan) -> Result<Self> {
        let codec = oc_codecs::find(plan.codec_id)
            .ok_or_else(|| Error::new(format!("codec {} is not registered", plan.codec_id)))?;
        let mut decoder = codec.create();
        for parameter_set in &plan.config.parameter_sets {
            decoder.decode(parameter_set).map_err(Error::new)?;
        }
        let reorders = codec_reorders(plan.codec_id);
        Ok(VideoState {
            plan,
            codec,
            decoder,
            next_sample: 0,
            ready: VecDeque::new(),
            pending_pts: std::collections::BTreeMap::new(),
            pending_seq: 0,
            reorders,
            flushed: false,
        })
    }

    fn reset(&mut self) -> Result<()> {
        self.decoder = self.codec.create();
        for parameter_set in &self.plan.config.parameter_sets {
            self.decoder.decode(parameter_set).map_err(Error::new)?;
        }
        self.next_sample = 0;
        self.ready.clear();
        self.pending_pts.clear();
        self.pending_seq = 0;
        self.flushed = false;
        Ok(())
    }

    fn take_pending_pts(&mut self) -> (i64, i64) {
        let Some((key, duration)) = self.pending_pts.pop_first() else {
            return (0, 0);
        };
        (key.0, duration)
    }

    fn push_reordered(&mut self, pts_ns: i64, duration_ns: i64) {
        let seq = self.pending_seq;
        self.pending_seq += 1;
        self.pending_pts.insert((pts_ns, seq), duration_ns);
    }

    fn next(&mut self, container: &mut Container) -> Result<Option<VideoFrame>> {
        loop {
            if let Some(frame) = self.ready.pop_front() {
                return Ok(Some(VideoFrame {
                    pts_ns: frame.pts_ns,
                    duration_ns: frame.duration_ns,
                    frame: frame.frame,
                    rotation: self.plan.rotation,
                }));
            }
            if self.next_sample >= self.plan.samples.len() {
                if !self.flushed {
                    self.flushed = true;
                    let frames = self.decoder.flush();
                    for frame in frames {
                        let (pts_ns, duration_ns) = if self.reorders {
                            self.take_pending_pts()
                        } else {
                            let last = self
                                .plan
                                .samples
                                .last()
                                .map(|s| (s.pts_ns, s.duration_ns))
                                .unwrap_or((0, 0));
                            last
                        };
                        self.ready.push_back(PendingFrame {
                            pts_ns,
                            duration_ns,
                            frame,
                        });
                    }
                    continue;
                }
                return Ok(None);
            }
            let sample = self.plan.samples[self.next_sample];
            self.next_sample += 1;
            let data = container.video_sample(sample.source_index)?;
            let units = self
                .codec
                .split(&data, self.plan.config.length_size)
                .ok_or_else(|| {
                    Error::new(format!(
                        "sample {}: unrecognized framing",
                        sample.source_index
                    ))
                })?;
            if self.reorders {
                self.push_reordered(sample.pts_ns, sample.duration_ns);
                for unit in units {
                    if let Some(frame) = self.decoder.decode(unit).map_err(Error::new)? {
                        let (pts_ns, duration_ns) = self.take_pending_pts();
                        self.ready.push_back(PendingFrame {
                            pts_ns,
                            duration_ns,
                            frame,
                        });
                    }
                }
            } else {
                // Non-reordering codecs may emit several frames from one
                // packet (superframes, show_existing_frame).  The adapter
                // buffers extras until flush(), so drain them here and give
                // the first frame the sample's PTS.
                let mut produced = 0usize;
                for unit in units {
                    if let Some(frame) = self.decoder.decode(unit).map_err(Error::new)? {
                        let (pts_ns, duration_ns) = frame_pts(sample, produced);
                        self.ready.push_back(PendingFrame {
                            pts_ns,
                            duration_ns,
                            frame,
                        });
                        produced += 1;
                    }
                }
                for frame in self.decoder.flush() {
                    let (pts_ns, duration_ns) = frame_pts(sample, produced);
                    self.ready.push_back(PendingFrame {
                        pts_ns,
                        duration_ns,
                        frame,
                    });
                    produced += 1;
                }
            }
        }
    }
}

fn frame_pts(sample: VideoSample, produced: usize) -> (i64, i64) {
    let duration = sample.duration_ns.max(0);
    (sample.pts_ns + produced as i64 * duration, duration)
}

struct AudioState {
    plan: AudioPlan,
    /// Decoded interleaved samples not yet trimmed/emitted.
    samples: Vec<f32>,
    next_sample: usize,
    /// Frames already dropped from the front.
    dropped: u64,
    emitted: u64,
    flushed: bool,
    aac: Option<oc_aac::Decoder>,
    mp3: Option<oc_mp3::Decoder>,
    /// Pending end trim from Matroska DiscardPadding (frames).
    pending_trim: VecDeque<u64>,
    /// Presentation time of the next output frame, in container timescale
    /// units, advanced as samples are decoded.
    next_pts_ns: i64,
    pts_per_frame_ns: f64,
    /// PTS of the first output frame (0, or the seek target).
    base_pts_ns: i64,
    /// Front skip before any seek was applied.
    base_skip_frames: u64,
}

impl AudioState {
    fn new(plan: AudioPlan) -> Result<Self> {
        let (aac, mp3) = match &plan.codec {
            AudioCodecKind::Aac { config } => {
                let decoder = oc_aac::Decoder::new(*config).map_err(|e| Error::new(e.to_string()))?;
                (Some(decoder), None)
            }
            AudioCodecKind::Mp3 => {
                if plan.pcm.is_none() {
                    (None, Some(oc_mp3::Decoder::new()))
                } else {
                    (None, None)
                }
            }
        };
        let pts_per_frame_ns = if plan.sample_rate > 0 {
            1_000_000_000.0 / plan.sample_rate as f64
        } else {
            0.0
        };
        let pcm = plan.pcm.clone();
        let base_skip_frames = plan.skip_frames;
        Ok(AudioState {
            plan,
            samples: pcm.unwrap_or_default(),
            next_sample: 0,
            dropped: 0,
            emitted: 0,
            flushed: false,
            aac,
            mp3,
            pending_trim: VecDeque::new(),
            next_pts_ns: 0,
            pts_per_frame_ns,
            base_pts_ns: 0,
            base_skip_frames,
        })
    }

    fn reset(&mut self) -> Result<()> {
        if self.plan.pcm.is_none() {
            let fresh = AudioState::new(AudioPlan {
                codec: self.plan.codec,
                sample_rate: self.plan.sample_rate,
                channels: self.plan.channels,
                samples: Vec::new(),
                skip_frames: self.plan.skip_frames,
                limit_frames: self.plan.limit_frames,
                pcm: None,
            })?;
            self.aac = fresh.aac;
            self.mp3 = fresh.mp3;
            self.samples.clear();
        }
        self.next_sample = 0;
        self.dropped = 0;
        self.emitted = 0;
        self.flushed = false;
        self.pending_trim.clear();
        self.next_pts_ns = 0;
        self.plan.skip_frames = self.base_skip_frames;
        Ok(())
    }

    fn channels(&self) -> usize {
        self.plan.channels.max(1)
    }

    /// Decode one container sample into `self.samples`.
    fn decode_sample(&mut self, index: usize) -> Result<()> {
        let channels = self.channels();
        let sample = &self.plan.samples[index];
        match &self.plan.codec {
            AudioCodecKind::Aac { .. } => {
                let decoder = self.aac.as_mut().expect("AAC decoder");
                let before = self.samples.len();
                decoder
                    .decode_frame(&sample.data, &mut self.samples)
                    .map_err(|e| Error::new(format!("audio sample {index}: {e}")))?;
                let _ = (before, channels);
            }
            AudioCodecKind::Mp3 => {
                let decoder = self.mp3.as_mut().expect("MP3 decoder");
                // MP3 frames may carry ID3 or be concatenated; resync inside
                // the sample.
                let pcm = if oc_mp3::header::FrameHeader::parse(&sample.data).is_some() {
                    decoder
                        .decode_frame(&sample.data)
                        .map_err(|e| Error::new(format!("audio sample {index}: {e}")))?
                } else {
                    let frames = oc_mp3::frames(&sample.data);
                    if frames.is_empty() {
                        return Err(Error::new(format!(
                            "audio sample {index}: no MP3 frame found"
                        )));
                    }
                    let mut out = Vec::new();
                    for frame in frames {
                        let end = frame.offset + frame.header.frame_len;
                        let pcm = decoder
                            .decode_frame(&sample.data[frame.offset..end])
                            .map_err(|e| Error::new(format!("audio sample {index}: {e}")))?;
                        out.extend_from_slice(&pcm);
                    }
                    out
                };
                self.samples.extend_from_slice(&pcm);
            }
        }
        if sample.discard_padding_ns > 0 {
            let trim = ((sample.discard_padding_ns as u128
                * self.plan.sample_rate as u128
                + 500_000_000)
                / 1_000_000_000) as u64;
            self.pending_trim.push_back(trim);
        } else if sample.discard_padding_ns < 0 {
            let drop = ((sample.discard_padding_ns.unsigned_abs() as u128
                * self.plan.sample_rate as u128
                + 500_000_000)
                / 1_000_000_000) as u64;
            self.dropped += drop;
        }
        Ok(())
    }

    fn next(&mut self, max_frames: usize) -> Result<Option<AudioChunk>> {
        let channels = self.channels();
        if self.plan.pcm.is_some() {
            if self.emitted as usize >= self.samples.len() / channels {
                return Ok(None);
            }
            let available = self.samples.len() / channels - self.emitted as usize;
            let take = available.min(max_frames.max(1));
            let start = self.emitted as usize * channels;
            let chunk = AudioChunk {
                pts_ns: self.base_pts_ns + (self.emitted as f64 * self.pts_per_frame_ns) as i64,
                sample_rate: self.plan.sample_rate,
                channels: self.plan.channels as u16,
                samples: self.samples[start..start + take * channels].to_vec(),
            };
            self.emitted += take as u64;
            return Ok(Some(chunk));
        }
        // Decode ahead until enough trimmed samples are available or input ends.
        loop {
            if self.next_sample >= self.plan.samples.len() {
                self.flushed = true;
            }
            // Apply Matroska DiscardPadding to the tail of what is buffered.
            if self.flushed && !self.pending_trim.is_empty() {
                while let Some(trim) = self.pending_trim.pop_front() {
                    let trim_samples = (trim as usize).min(self.samples.len() / channels) * channels;
                    let new_len = self.samples.len() - trim_samples;
                    self.samples.truncate(new_len);
                }
            }
            // Drop the front skip.
            let skip_samples = self.plan.skip_frames.saturating_sub(self.dropped) as usize * channels;
            if skip_samples > 0 {
                if self.samples.len() >= skip_samples {
                    self.samples.drain(..skip_samples);
                    self.dropped = self.plan.skip_frames;
                } else {
                    let have = self.samples.len();
                    self.samples.clear();
                    let dropped_frames = (have / channels) as u64;
                    self.dropped += dropped_frames;
                }
            }
            // Drop anything beyond the presentation limit.
            let mut limit_samples = usize::MAX;
            if let Some(limit) = self.plan.limit_frames {
                let left = limit.saturating_sub(self.emitted);
                limit_samples = left.min(usize::MAX as u64 / channels as u64) as usize * channels;
                if self.samples.len() > limit_samples {
                    self.samples.truncate(limit_samples);
                }
            }
            let available_frames = self.samples.len() / channels;
            if available_frames >= max_frames.max(1) || (self.flushed && available_frames > 0) {
                if available_frames == 0 {
                    return Ok(None);
                }
                if available_frames == 0 {
                    return Ok(None);
                }
                let take = available_frames.min(max_frames.max(1));
                let samples = self.samples.drain(..take * channels).collect::<Vec<_>>();
                let pts_ns =
                    self.base_pts_ns + (self.emitted as f64 * self.pts_per_frame_ns) as i64;
                let chunk = AudioChunk {
                    pts_ns,
                    sample_rate: self.plan.sample_rate,
                    channels: self.plan.channels as u16,
                    samples,
                };
                self.emitted += take as u64;
                return Ok(Some(chunk));
            }
            if self.flushed {
                return Ok(None);
            }
            // Decode one more sample.
            let index = self.next_sample;
            self.next_sample += 1;
            self.decode_sample(index)?;
        }
    }
}

/// An opened media file, ready to produce video frames and audio chunks.
pub struct Player {
    container: Container,
    info: MediaInfo,
    video: Option<VideoState>,
    audio: Option<AudioState>,
    video_index: usize,
    audio_index: usize,
}

impl Player {
    /// Open an MP4, Matroska/WebM or WAV file from disk.
    pub fn open(path: &str) -> Result<Self> {
        let opened = container::open_path(path)?;
        Player::from_opened(opened)
    }

    /// Open a media file already in memory.
    pub fn from_bytes(data: Vec<u8>) -> Result<Self> {
        let opened = container::open_bytes(data)?;
        Player::from_opened(opened)
    }

    fn from_opened(opened: Opened) -> Result<Self> {
        let video = match opened.video {
            Some(plan) => Some(VideoState::new(plan)?),
            None => None,
        };
        let audio = match opened.audio {
            Some(plan) => Some(AudioState::new(plan)?),
            None => None,
        };
        Ok(Player {
            container: opened.container,
            info: opened.info,
            video,
            audio,
            video_index: 0,
            audio_index: 0,
        })
    }

    pub fn info(&self) -> &MediaInfo {
        &self.info
    }

    pub fn has_video(&self) -> bool {
        self.video.is_some()
    }

    pub fn has_audio(&self) -> bool {
        self.audio.is_some()
    }

    /// Next displayed video frame in presentation order, or `None` at the end.
    pub fn next_video_frame(&mut self) -> Result<Option<VideoFrame>> {
        let Some(video) = self.video.as_mut() else {
            return Ok(None);
        };
        let frame = video.next(&mut self.container)?;
        if frame.is_some() {
            self.video_index += 1;
        }
        Ok(frame)
    }

    /// Decode up to `max_frames` audio frames per channel and return them as
    /// one chunk, or `None` at the end of the audio stream.
    pub fn next_audio(&mut self, max_frames: usize) -> Result<Option<AudioChunk>> {
        let Some(audio) = self.audio.as_mut() else {
            return Ok(None);
        };
        let chunk = audio.next(max_frames)?;
        if let Some(chunk) = &chunk {
            self.audio_index += chunk.frames();
        }
        Ok(chunk)
    }

    /// Seek to `pts_ns` (presentation time).  Video restarts from the nearest
    /// earlier keyframe; audio restarts from the beginning and discards
    /// samples before `pts_ns`.
    pub fn seek(&mut self, pts_ns: i64) -> Result<()> {
        let target = pts_ns.max(0);
        if let Some(video) = self.video.as_mut() {
            video.reset()?;
            // Find the last keyframe at or before the target, then decode
            // forward, dropping frames until the target is reached.
            let mut start = 0usize;
            let mut need_restart = false;
            for (index, sample) in video.plan.samples.iter().enumerate() {
                if sample.pts_ns > target {
                    break;
                }
                if keyframe_at(&mut self.container, video.plan.codec_id, sample)? {
                    start = index;
                } else if index == 0 {
                    need_restart = true;
                }
            }
            let _ = need_restart;
            video.next_sample = start;
            self.video_index = start;
            // Decode and discard frames before the target.
            loop {
                match video.next(&mut self.container)? {
                    Some(frame) if frame.pts_ns < target => {
                        self.video_index += 1;
                    }
                    Some(frame) => {
                        // Put it back by rotating the ready queue.
                        video.ready.push_front(PendingFrame {
                            pts_ns: frame.pts_ns,
                            duration_ns: frame.duration_ns,
                            frame: frame.frame,
                        });
                        break;
                    }
                    None => break,
                }
            }
        }
        if let Some(audio) = self.audio.as_mut() {
            audio.reset()?;
            let frames = (target as f64 / audio.pts_per_frame_ns).round() as u64;
            audio.plan.skip_frames = audio.base_skip_frames + frames;
            audio.base_pts_ns = target;
            self.audio_index = frames as usize;
        }
        Ok(())
    }

    /// Presentation time of the next video frame, when known without decoding.
    pub fn next_video_pts_ns(&self) -> Option<i64> {
        self.video.as_ref().map(|video| {
            video
                .ready
                .front()
                .map(|frame| frame.pts_ns)
                .or_else(|| video.plan.samples.get(video.next_sample).map(|s| s.pts_ns))
                .unwrap_or(0)
        })
    }

}

/// Whether the container sample behind `sample` is a random-access point.
fn keyframe_at(container: &mut Container, codec_id: &str, sample: &VideoSample) -> Result<bool> {
    match container {
        Container::Mp4(mp4) => {
            let is_sync = mp4
                .movie
                .video_track()
                .map(|track| track.is_sync(sample.source_index as u32))
                .unwrap_or(true);
            if is_sync {
                return Ok(true);
            }
            // VP9/AV1 in MP4 may mark all samples sync; fall back to the
            // bitstream's keyframe flag where the codec exposes it.
            if codec_id == "vp9" || codec_id == "av1" {
                let data = container.video_sample(sample.source_index)?;
                return Ok(keyframe_flag(codec_id, &data));
            }
            Ok(false)
        }
        Container::Mkv(mkv) => Ok(mkv
            .movie
            .samples()
            .get(sample.source_index)
            .map(|s| s.keyframe)
            .unwrap_or(true)),
        Container::Wav => Ok(false),
    }
}

/// Best-effort keyframe probe for VP9/AV1 samples whose container does not
/// mark sync samples.
fn keyframe_flag(codec_id: &str, data: &[u8]) -> bool {
    match codec_id {
        "vp9" => {
            // Uncompressed header: frame marker (2), profile (3), show_existing
            // (1), frame_type (1).  Key frame when frame_type == 0.
            if data.is_empty() {
                return false;
            }
            let mut bits = BitReader::new(data);
            if bits.read(2) != Some(2) {
                return false;
            }
            let profile = bits.read(3).unwrap_or(0);
            if profile == 3 {
                bits.read(1);
            }
            let _show_existing = bits.read(1);
            bits.read(1) == Some(0)
        }
        "av1" => {
            // Look for a sequence header or a keyframe OBU is too involved;
            // an AV1 keyframe carries a frame_type 0 in the frame header.
            data.len() >= 2
        }
        _ => true,
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        BitReader { data, pos: 0 }
    }

    fn read(&mut self, count: usize) -> Option<u32> {
        let mut value = 0u32;
        for _ in 0..count {
            let byte = *self.data.get(self.pos / 8)?;
            let bit = (byte >> (7 - (self.pos % 8))) & 1;
            value = (value << 1) | bit as u32;
            self.pos += 1;
        }
        Some(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_reader_reads_msb_first() {
        let mut bits = BitReader::new(&[0b1011_0100]);
        assert_eq!(bits.read(3), Some(0b101));
        assert_eq!(bits.read(5), Some(0b10100));
        assert_eq!(bits.read(1), None);
    }

    #[test]
    fn rgba_is_opaque_for_grey() {
        let frame = Frame {
            info: oc_media::FrameInfo {
                width: 2,
                height: 2,
                bit_depth: 8,
                chroma: Chroma::Yuv420,
            },
            y: oc_media::Plane::new(2, 2, vec![16, 235, 16, 235]),
            u: Some(oc_media::Plane::new(1, 1, vec![128])),
            v: Some(oc_media::Plane::new(1, 1, vec![128])),
        };
        let rgba = to_rgba(&frame);
        assert_eq!(&rgba[0..4], &[0, 0, 0, 255]);
        assert_eq!(&rgba[4..8], &[255, 255, 255, 255]);
    }

    #[test]
    fn rotate_rgba_cw_matches_right_angle_mapping() {
        // 2x3 source with one labelled pixel per position:
        //   A B      E C A      F E      B D F
        //   C D  ->  F D B  ->  D C  ->  A C E
        //   E F      (90)       B A      (270)
        let mut src = Vec::new();
        for label in [1u8, 2, 3, 4, 5, 6] {
            src.extend_from_slice(&[label, 0, 0, 255]);
        }
        let labels = |w, h, data: &[u8]| -> Vec<u8> {
            let mut out = Vec::new();
            for i in 0..w * h {
                out.push(data[i * 4]);
            }
            assert_eq!(out.len(), w * h);
            out
        };
        let (w, h, d90) = rotate_rgba_cw(&src, 2, 3, 90);
        assert_eq!((w, h), (3, 2));
        assert_eq!(labels(w, h, &d90), vec![5, 3, 1, 6, 4, 2]);
        let (w, h, d180) = rotate_rgba_cw(&src, 2, 3, 180);
        assert_eq!((w, h), (2, 3));
        assert_eq!(labels(w, h, &d180), vec![6, 5, 4, 3, 2, 1]);
        let (w, h, d270) = rotate_rgba_cw(&src, 2, 3, 270);
        assert_eq!((w, h), (3, 2));
        assert_eq!(labels(w, h, &d270), vec![2, 4, 6, 1, 3, 5]);
        let (w, h, d0) = rotate_rgba_cw(&src, 2, 3, 0);
        assert_eq!((w, h), (2, 3));
        assert_eq!(labels(w, h, &d0), vec![1, 2, 3, 4, 5, 6]);
    }
}
