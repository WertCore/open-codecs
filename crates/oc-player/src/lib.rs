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
//!
//! Sound is AAC, MP3, Apple Lossless or PCM.
//!
//! Video decodes on several threads. A picture that cannot be decoded is left
//! out, and playback goes on; [`Player::lost_pictures`] counts them. Audio is
//! silent there.

mod container;
mod rgba;

use std::collections::{BTreeMap, VecDeque};

use oc_media::{default_threads, Chroma, Codec, Decoder, Frame};

pub use rgba::{chroma_weights, luma_weights, matrix_of, reduced, to_rgba};

pub use container::{AudioCodecKind, AudioPlan, AudioSample, Container, Opened, VideoPlan, VideoSample};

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

impl From<oc_mkv::Error> for Error {
    fn from(value: oc_mkv::Error) -> Self {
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
    /// Transfer characteristics that the container names, by H.273: 16 is PQ,
    /// 18 is HLG and 2 unspecified.
    pub transfer: u8,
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
        let mut out = Vec::new();
        self.frame.write_planar(&mut out);
        out
    }

    /// NV12 (8-bit 4:2:0 semi-planar) for a renderer surface.
    pub fn to_nv12(&self) -> Vec<u8> {
        oc_media::convert::to_nv12(&self.frame).data
    }

    /// P010 (10-bit 4:2:0 semi-planar, left aligned in 16-bit words).
    pub fn to_p010(&self) -> Vec<u8> {
        oc_media::convert::to_p010(&self.frame).data
    }

    /// Packed 8-bit RGBA for a screen (see [`to_rgba`]), rotated to presentation
    /// orientation (`display_width` x `display_height`).
    pub fn to_rgba(&self) -> Vec<u8> {
        self.upright(&self.frame).2
    }

    /// The same for a screen with no more than `max_dim` pixels along the
    /// longer side, 0 for any number: width, height and pixels of a frame that
    /// is smaller than this one if that saves time. It may still be larger than
    /// `max_dim`, but less than twice for most sizes.
    pub fn to_rgba_near(&self, max_dim: usize) -> (usize, usize, Vec<u8>) {
        match max_dim {
            0 => self.upright(&self.frame),
            _ => match rgba::reduced(&self.frame, max_dim) {
                Some(frame) => self.upright(&frame),
                None => self.upright(&self.frame),
            },
        }
    }

    /// Like [`Self::to_rgba_near`], but returns the frame in coded orientation
    /// without applying [`Self::rotation`]; the renderer applies the rotation
    /// when presenting (for example with an `ANativeWindow` buffer transform).
    pub fn to_rgba_near_unrotated(&self, max_dim: usize) -> (usize, usize, Vec<u8>) {
        let whole = || {
            let width = self.frame.info.width;
            let height = self.frame.info.height;
            (width, height, to_rgba(&self.frame))
        };
        match max_dim {
            0 => whole(),
            _ => match rgba::reduced(&self.frame, max_dim) {
                Some(frame) => {
                    let (width, height) = (frame.info.width, frame.info.height);
                    (width, height, to_rgba(&frame))
                }
                None => whole(),
            },
        }
    }

    /// Dimensions that [`Self::write_rgba_near_unrotated`] will produce.
    pub fn rgba_near_unrotated_size(&self, max_dim: usize) -> (usize, usize) {
        match max_dim {
            0 => (self.frame.info.width, self.frame.info.height),
            _ => rgba::reduced_dims(&self.frame, max_dim),
        }
    }

    /// Write packed RGBA in coded orientation directly into `dst` (row stride
    /// `stride` bytes, at least `width * 4`, with at least `stride * height`
    /// bytes available) without allocating a frame-sized buffer. Returns the
    /// width and height written.
    pub fn write_rgba_near_unrotated(
        &self,
        max_dim: usize,
        dst: &mut [u8],
        stride: usize,
    ) -> (usize, usize) {
        match max_dim {
            0 => {
                let (width, height) = (self.frame.info.width, self.frame.info.height);
                rgba::write_rgba(&self.frame, dst, stride);
                (width, height)
            }
            _ => match rgba::reduced(&self.frame, max_dim) {
                Some(frame) => {
                    let (width, height) = (frame.info.width, frame.info.height);
                    rgba::write_rgba(&frame, dst, stride);
                    (width, height)
                }
                None => {
                    let (width, height) = (self.frame.info.width, self.frame.info.height);
                    rgba::write_rgba(&self.frame, dst, stride);
                    (width, height)
                }
            },
        }
    }

    fn upright(&self, frame: &Frame) -> (usize, usize, Vec<u8>) {
        let (width, height) = (frame.info.width, frame.info.height);
        rotate_rgba_cw(to_rgba(frame), width, height, self.rotation)
    }
}

/// Rotate packed RGBA clockwise by a multiple of 90 degrees, returning
/// `(width, height, pixels)` in the new orientation.
fn rotate_rgba_cw(
    src: Vec<u8>,
    width: usize,
    height: usize,
    rotation: u16,
) -> (usize, usize, Vec<u8>) {
    let pixels = width * height;
    if src.len() < pixels * 4 {
        return (width, height, src);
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
        _ => (width, height, src),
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
    threads: usize,
    next_sample: usize,
    /// Decoded frames not yet handed out, in display order.
    ready: VecDeque<PendingFrame>,
    /// Whether pictures come out later than their samples go in, because the
    /// decoder reorders them or works on several at a time. Then a picture
    /// takes the smallest time in `pending`, as they come in display order.
    delayed: bool,
    /// Times and durations of samples whose pictures did not come out yet, by
    /// time and order of decoding.
    pending: BTreeMap<(i64, usize), i64>,
    /// Time and duration of the last picture that got one.
    latest: Option<(i64, i64)>,
    /// Time of the last frame that was handed out.
    shown: Option<i64>,
    leading: LeadingPictures,
    /// The same for H.264, which has no type of its own for them: whether nothing
    /// was decoded yet, and the time of the first picture unless it is an IDR
    /// picture. Those shown before it may refer to what is not there.
    fresh: bool,
    first_pts: Option<i64>,
    flushed: bool,
    /// Whether times may be off since a picture was lost, for which there can
    /// be more than one error.
    damaged: bool,
    lost: usize,
    /// The first error, until there is a picture. A stream without any is not
    /// one that the decoder supports.
    failure: Option<String>,
    decoded: bool,
}

/// Samples that may fail before the first picture is there.
const PATIENCE: usize = 60;

/// Finds pictures that the HEVC decoder skips without a word: those that
/// follow the picture it started from but use others before it (RASL, 8.1.3).
struct LeadingPictures {
    first: bool,
    skipped: bool,
}

impl LeadingPictures {
    fn new() -> Self {
        LeadingPictures {
            first: true,
            skipped: false,
        }
    }

    /// Whether the picture in these units is skipped.
    fn skips(&mut self, units: &[&[u8]]) -> bool {
        let mut skips = false;
        for unit in units.iter().filter(|unit| !unit.is_empty()) {
            let kind = unit[0] >> 1 & 63;
            // Further slices of a picture say nothing new.
            if kind < 32 && unit.get(2).map_or(true, |byte| byte & 0x80 == 0) {
                continue;
            }
            match kind {
                8 | 9 => skips = self.skipped,
                // Broken links are like the start of a stream.
                16..=23 => {
                    self.skipped = self.first || kind <= 18;
                    self.first = false;
                }
                // The end of a sequence or of the stream.
                36 | 37 => self.first = true,
                _ => {}
            }
        }
        skips
    }
}

impl VideoState {
    fn new(plan: VideoPlan, threads: usize) -> Result<Self> {
        let codec = oc_codecs::find(plan.codec_id)
            .ok_or_else(|| Error::new(format!("codec {} is not registered", plan.codec_id)))?;
        let mut state = VideoState {
            delayed: !matches!(plan.codec_id, "vp8" | "vp9"),
            plan,
            codec,
            decoder: codec.create_with_threads(threads),
            threads,
            next_sample: 0,
            ready: VecDeque::new(),
            pending: BTreeMap::new(),
            latest: None,
            shown: None,
            leading: LeadingPictures::new(),
            fresh: true,
            first_pts: None,
            flushed: false,
            damaged: false,
            lost: 0,
            failure: None,
            decoded: false,
        };
        state.restart(0);
        Ok(state)
    }

    /// Starts over with sample `from`.
    fn restart(&mut self, from: usize) {
        self.decoder = self.codec.create_with_threads(self.threads);
        for parameter_set in &self.plan.config.parameter_sets {
            // If it is needed after all, pictures will fail.
            if let Err(error) = self.decoder.decode(parameter_set) {
                self.failure.get_or_insert(error);
            }
        }
        self.next_sample = from;
        self.ready.clear();
        self.pending.clear();
        self.latest = None;
        self.leading = LeadingPictures::new();
        self.fresh = true;
        self.first_pts = None;
        self.flushed = false;
        self.damaged = false;
    }

    /// Starts over with the next sample, a keyframe, after what is left of the
    /// ones before it. That puts times right again.
    fn resume(&mut self) {
        for result in self.decoder.flush() {
            self.take(result, None);
        }
        let ready = std::mem::take(&mut self.ready);
        self.restart(self.next_sample);
        self.ready = ready;
    }

    /// Goes to the first frame that is not before `target`.
    fn seek(&mut self, container: &mut Container, target: i64) -> Result<()> {
        let mut from = 0;
        for (index, sample) in self.plan.samples.iter().enumerate().rev() {
            if sample.pts_ns <= target && keyframe_at(container, self.plan.codec_id, sample)? {
                from = index;
                break;
            }
        }
        self.restart(from);
        // Pictures before the target are not missing in what follows, such as
        // those of an open GOP that need the one before it.
        let lost = self.lost;
        while let Some(frame) = self.next_frame(container)? {
            if frame.pts_ns >= target {
                self.ready.push_front(frame);
                break;
            }
        }
        self.lost = lost;
        Ok(())
    }

    fn set_threads(&mut self, container: &mut Container, threads: usize) -> Result<()> {
        if threads == self.threads {
            return Ok(());
        }
        self.threads = threads;
        // The new decoder needs all that the next frame refers to.
        match self.shown {
            Some(shown) => self.seek(container, shown + 1),
            None => {
                self.restart(0);
                Ok(())
            }
        }
    }

    /// Takes what became of a picture. `time` is that of a decoder without
    /// delay, and otherwise it is the next one in order.
    fn take(&mut self, result: std::result::Result<Frame, String>, time: Option<(i64, i64)>) {
        let time = time.or_else(|| {
            let ((pts_ns, _), duration_ns) = self.pending.pop_first()?;
            Some((pts_ns, duration_ns))
        });
        // More pictures than samples, or several errors for one picture.
        let next = || self.latest.map_or((0, 0), |(pts, duration)| (pts + duration, duration));
        match result {
            Ok(mut frame) => {
                frame.info.color = frame.info.color.or(self.plan.color);
                let (pts_ns, duration_ns) = time.unwrap_or_else(next);
                self.latest = Some((pts_ns, duration_ns));
                self.decoded = true;
                self.ready.push_back(PendingFrame {
                    pts_ns,
                    duration_ns,
                    frame,
                });
            }
            Err(error) => {
                self.latest = time.or(self.latest);
                self.lose(error);
            }
        }
    }

    fn lose(&mut self, error: String) {
        self.lost += 1;
        self.damaged = true;
        self.failure.get_or_insert(error);
    }

    fn next(&mut self, container: &mut Container) -> Result<Option<VideoFrame>> {
        let rotation = self.plan.rotation;
        let next = self.next_frame(container)?;
        self.shown = next.as_ref().map(|frame| frame.pts_ns).or(self.shown);
        Ok(next.map(|frame| VideoFrame {
            pts_ns: frame.pts_ns,
            duration_ns: frame.duration_ns,
            frame: frame.frame,
            rotation,
        }))
    }

    fn next_frame(&mut self, container: &mut Container) -> Result<Option<PendingFrame>> {
        loop {
            if let Some(frame) = self.ready.pop_front() {
                return Ok(Some(frame));
            }
            if !self.decoded && (self.flushed || self.lost >= PATIENCE) {
                if let Some(error) = self.failure.take() {
                    return Err(Error(error));
                }
            }
            if self.flushed {
                return Ok(None);
            }
            match self.plan.samples.get(self.next_sample).copied() {
                Some(sample) => {
                    if self.damaged && keyframe_at(container, self.plan.codec_id, &sample)? {
                        self.resume();
                        continue;
                    }
                    self.next_sample += 1;
                    self.feed(container, sample)?;
                }
                None => {
                    self.flushed = true;
                    for result in self.decoder.flush() {
                        self.take(result, None);
                    }
                }
            }
        }
    }

    fn feed(&mut self, container: &mut Container, sample: VideoSample) -> Result<()> {
        let data = container.video_sample(sample.source_index)?;
        let Some(units) = self.codec.split(&data, self.plan.config.length_size) else {
            self.lose(format!("sample {}: unrecognized framing", sample.source_index));
            return Ok(());
        };
        if self.plan.codec_id == "avc" {
            if std::mem::take(&mut self.fresh) {
                let idr = units.iter().any(|unit| unit.first().is_some_and(|byte| byte & 31 == 5));
                self.first_pts = Some(sample.pts_ns).filter(|_| !idr);
            } else if let Some(first) = self.first_pts {
                if sample.pts_ns < first {
                    // The decoder does not return them, and errors in them are not
                    // lost pictures.
                    for unit in units {
                        if let Ok(Some(frame)) = self.decoder.decode(unit) {
                            self.take(Ok(frame), None);
                        }
                    }
                    return Ok(());
                }
                if units.iter().any(|unit| unit.first().is_some_and(|byte| byte & 31 == 5)) {
                    self.first_pts = None;
                }
            }
        }
        if self.delayed {
            let skipped = self.plan.codec_id == "hevc" && self.leading.skips(&units);
            if !skipped {
                let key = (sample.pts_ns, sample.source_index);
                self.pending.insert(key, sample.duration_ns);
            }
            for unit in units {
                if let Some(result) = self.decoder.decode(unit).transpose() {
                    self.take(result, None);
                }
            }
            return Ok(());
        }
        // These decode right away, and may have several frames in one packet
        // (superframes), of which all but the first are left for `flush`.
        let mut results = Vec::new();
        for unit in units {
            results.extend(self.decoder.decode(unit).transpose());
        }
        results.extend(self.decoder.flush());
        for (produced, result) in results.into_iter().enumerate() {
            self.take(result, Some(frame_pts(sample, produced)));
        }
        Ok(())
    }
}

fn frame_pts(sample: VideoSample, produced: usize) -> (i64, i64) {
    let duration = sample.duration_ns.max(0);
    (sample.pts_ns + produced as i64 * duration, duration)
}

struct AudioState {
    plan: AudioPlan,
    /// Decoded interleaved samples not yet trimmed/emitted, or all of a WAV
    /// file.
    samples: Vec<f32>,
    pcm: bool,
    /// Where each packet starts, in frames from the start of the first one.
    starts: Vec<u64>,
    /// Where `samples` ends, counted in the same way.
    position: u64,
    next_sample: usize,
    /// Frames to drop from the front of what is decoded, of which `dropped`
    /// are gone.
    skip_frames: u64,
    dropped: u64,
    emitted: u64,
    /// Frames to hand out before the presentation ends.
    limit_frames: Option<u64>,
    flushed: bool,
    decoder: AudioDecoder,
    /// Pending end trim from Matroska DiscardPadding (frames).
    pending_trim: VecDeque<u64>,
    /// PTS of the first output frame (0, or the seek target).
    base_pts_ns: i64,
    /// Samples before this one are only decoded for those after them.
    wanted_from: usize,
    lost: usize,
}

enum AudioDecoder {
    Aac(Box<oc_aac::Decoder>),
    /// And the samples of a packet before they are floats.
    Alac(Box<oc_alac::Decoder>, Vec<i32>),
    Mp3(Box<oc_mp3::Decoder>),
}

impl AudioDecoder {
    fn new(codec: AudioCodecKind) -> Result<Self> {
        Ok(match codec {
            AudioCodecKind::Aac { config } => {
                let decoder = oc_aac::Decoder::new_core(config).map_err(|e| Error::new(e.to_string()))?;
                AudioDecoder::Aac(Box::new(decoder))
            }
            AudioCodecKind::Alac { config } => {
                AudioDecoder::Alac(Box::new(oc_alac::Decoder::new(config)), Vec::new())
            }
            AudioCodecKind::Mp3 => AudioDecoder::Mp3(Box::default()),
        })
    }

    /// Appends what a packet decodes to, and returns whether all of it is good.
    fn decode(&mut self, data: &[u8], out: &mut Vec<f32>) -> bool {
        match self {
            AudioDecoder::Aac(decoder) => decoder.decode_frame(data, out).is_ok(),
            AudioDecoder::Alac(decoder, samples) => {
                samples.clear();
                if decoder.decode_packet(data, samples).is_err() {
                    return false;
                }
                let scale = 1.0 / (1u64 << (decoder.config().bit_depth - 1)) as f32;
                out.extend(samples.iter().map(|&sample| sample as f32 * scale));
                true
            }
            AudioDecoder::Mp3(decoder) => {
                // MP3 frames may carry ID3 or be concatenated; resync inside
                // the sample.
                let whole = oc_mp3::header::FrameHeader::parse(data).is_some();
                let frames = if whole { Vec::new() } else { oc_mp3::frames(data) };
                let mut parts = Vec::new();
                if whole {
                    parts.push(data);
                }
                for frame in &frames {
                    let end = frame.offset + frame.header.frame_len;
                    parts.push(&data[frame.offset..end.min(data.len())]);
                }
                let mut good = !parts.is_empty();
                for part in parts {
                    match decoder.decode_frame(part) {
                        Ok(pcm) => out.extend_from_slice(&pcm),
                        Err(_) => good = false,
                    }
                }
                good
            }
        }
    }
}

impl AudioState {
    fn new(mut plan: AudioPlan) -> Result<Self> {
        let pcm = plan.pcm.take();
        Ok(AudioState {
            pcm: pcm.is_some(),
            starts: packet_starts(&plan),
            position: 0,
            samples: pcm.unwrap_or_default(),
            next_sample: 0,
            skip_frames: plan.skip_frames,
            dropped: 0,
            emitted: 0,
            limit_frames: plan.limit_frames,
            flushed: false,
            decoder: AudioDecoder::new(plan.codec)?,
            pending_trim: VecDeque::new(),
            base_pts_ns: 0,
            wanted_from: 0,
            lost: 0,
            plan,
        })
    }

    /// Goes to the frame at `target`.
    fn seek(&mut self, target: i64) -> Result<()> {
        let rate = u128::from(self.plan.sample_rate);
        let frames = ((target as u128 * rate + 500_000_000) / 1_000_000_000) as u64;
        if self.pcm {
            self.emitted = frames.min((self.samples.len() / self.channels()) as u64);
            return Ok(());
        }
        self.decoder = AudioDecoder::new(self.plan.codec)?;
        self.samples.clear();
        self.pending_trim.clear();
        self.flushed = false;
        self.dropped = 0;
        self.emitted = 0;
        self.base_pts_ns = target;
        self.limit_frames = self.plan.limit_frames.map(|limit| limit.saturating_sub(frames));
        let wanted = self.plan.skip_frames.saturating_add(frames);
        self.wanted_from = self.starts.partition_point(|&start| start <= wanted).saturating_sub(1);
        // Frames overlap with the one before. Those of MP3 also borrow up to
        // 511 bytes from earlier ones, not counting their headers. Those of ALAC
        // stand alone.
        let before = match self.plan.codec {
            AudioCodecKind::Alac { .. } => 0,
            _ => 2,
        };
        let mut start = self.wanted_from.saturating_sub(before);
        if matches!(self.plan.codec, AudioCodecKind::Mp3) {
            let mut borrowed = 0;
            while start > 0 && borrowed < 511 {
                start -= 1;
                borrowed += self.plan.samples[start].size.saturating_sub(38);
            }
        }
        self.next_sample = start;
        self.position = self.starts.get(start).copied().unwrap_or(0);
        self.skip_frames = wanted - self.position;
        Ok(())
    }

    fn channels(&self) -> usize {
        self.plan.channels.max(1)
    }

    fn pts_ns(&self) -> i64 {
        let rate = i128::from(self.plan.sample_rate.max(1));
        self.base_pts_ns + (i128::from(self.emitted) * 1_000_000_000 / rate) as i64
    }

    /// Decode the next container sample into `self.samples`, or a part of the
    /// silence before it. One that is damaged becomes silence, so that what
    /// follows keeps its time.
    fn decode_sample(&mut self, container: &mut Container) {
        let index = self.next_sample;
        let channels = self.channels();
        let start = self.starts[index];
        if start > self.position {
            // Of what is dropped anyway, nothing has to be made.
            if self.samples.is_empty() && self.dropped < self.skip_frames {
                let skipped = (start - self.position).min(self.skip_frames - self.dropped);
                self.position += skipped;
                self.dropped += skipped;
                return;
            }
            let gap = (start - self.position).min(8192);
            self.samples.resize(self.samples.len() + gap as usize * channels, 0.0);
            self.position += gap;
            return;
        }
        // One that starts early takes the place of the end of the last one.
        let early = (self.position - start).min((self.samples.len() / channels) as u64);
        self.samples.truncate(self.samples.len() - early as usize * channels);
        self.next_sample += 1;
        let sample = self.plan.samples[index];
        let before = self.samples.len();
        let decoded = match container.audio_sample(sample.source_index) {
            Ok(data) => self.decoder.decode(&data, &mut self.samples),
            Err(_) => false,
        };
        let aac = matches!(self.decoder, AudioDecoder::Aac(_));
        if !decoded && aac {
            self.samples.truncate(before);
        }
        if self.samples.len() == before {
            let frames = self.plan.frames_per_sample as usize;
            self.samples.resize(before + frames * channels, 0.0);
        }
        self.position = start + ((self.samples.len() - before) / channels) as u64;
        if index >= self.wanted_from {
            self.lost += !decoded as usize;
        }
        let padding = sample.discard_padding_ns;
        let frames = ((u128::from(padding.unsigned_abs()) * u128::from(self.plan.sample_rate)
            + 500_000_000)
            / 1_000_000_000) as u64;
        if padding > 0 {
            self.pending_trim.push_back(frames);
        } else {
            self.dropped += frames;
        }
    }

    fn next(
        &mut self,
        container: &mut Container,
        max_frames: usize,
    ) -> Result<Option<AudioChunk>> {
        let channels = self.channels();
        if self.pcm {
            if self.emitted as usize >= self.samples.len() / channels {
                return Ok(None);
            }
            let available = self.samples.len() / channels - self.emitted as usize;
            let take = available.min(max_frames.max(1));
            let start = self.emitted as usize * channels;
            let chunk = AudioChunk {
                pts_ns: self.pts_ns(),
                sample_rate: self.plan.sample_rate,
                channels: self.plan.channels as u16,
                samples: self.samples[start..start + take * channels].to_vec(),
            };
            self.emitted += take as u64;
            return Ok(Some(chunk));
        }
        // Decode ahead until enough trimmed samples are available or input ends.
        loop {
            if self.limit_frames.is_some_and(|limit| self.emitted >= limit) {
                return Ok(None);
            }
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
            let skip_samples = self.skip_frames.saturating_sub(self.dropped) as usize;
            let skip_samples = skip_samples.saturating_mul(channels);
            if skip_samples > 0 {
                if self.samples.len() >= skip_samples {
                    self.samples.drain(..skip_samples);
                    self.dropped = self.skip_frames;
                } else {
                    let have = self.samples.len();
                    self.samples.clear();
                    let dropped_frames = (have / channels) as u64;
                    self.dropped += dropped_frames;
                }
            }
            // Drop anything beyond the presentation limit.
            if let Some(limit) = self.limit_frames {
                let left = limit.saturating_sub(self.emitted);
                let limit_samples = left.min(usize::MAX as u64 / channels as u64) as usize * channels;
                if self.samples.len() > limit_samples {
                    self.samples.truncate(limit_samples);
                }
            }
            let available_frames = self.samples.len() / channels;
            if available_frames >= max_frames.max(1) || (self.flushed && available_frames > 0) {
                let take = available_frames.min(max_frames.max(1));
                let samples = self.samples.drain(..take * channels).collect::<Vec<_>>();
                let pts_ns = self.pts_ns();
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
            self.decode_sample(container);
        }
    }
}

/// Where each packet of audio starts, in frames from the start of the first one.
/// They follow each other, but where the file has a gap or an overlap, as it
/// may after editing, its times count. Else sound and picture drift apart.
fn packet_starts(plan: &AudioPlan) -> Vec<u64> {
    let rate = i128::from(plan.sample_rate);
    let per_packet = u64::from(plan.frames_per_sample);
    let samples = &plan.samples;
    let (Some(first), Some(last)) = (samples.first(), samples.last()) else {
        return Vec::new();
    };
    let time = |sample: &AudioSample| -> u64 {
        let since = i128::from(sample.time_ns) - i128::from(first.time_ns);
        (since.max(0) * rate / 1_000_000_000) as u64
    };
    // Times that have no room for the sound are wrong, and so are those that
    // would make a video of more than a day.
    let usual = (samples.len() - 1) as u64 * per_packet;
    let day = 24 * 60 * 60 * u64::from(plan.sample_rate);
    let latest = samples.iter().map(time).max().unwrap_or(0);
    let usable = time(last) >= usual / 10 * 9 && latest <= usual.max(day);
    let (mut next, mut before) = (0, 0);
    let follow = |sample: &AudioSample| {
        let time = time(sample);
        // A smaller difference is rounding, and time does not go back.
        let forward = time > before;
        before = before.max(time);
        if usable && forward && time.abs_diff(next) > per_packet / 2 {
            next = time.max(next.saturating_sub(per_packet));
        }
        let start = next;
        next += per_packet;
        start
    };
    samples.iter().map(follow).collect()
}

/// An opened media file, ready to produce video frames and audio chunks.
pub struct Player {
    container: Container,
    info: MediaInfo,
    video: Option<VideoState>,
    audio: Option<AudioState>,
    audio_problem: Option<String>,
}

impl Player {
    /// Open an MP4, Matroska/WebM or WAV file from disk, for playback: video
    /// decodes on [`default_threads`].
    pub fn open(path: &str) -> Result<Self> {
        Player::open_with_threads(path, default_threads())
    }

    /// Open a file with a number of threads for video. Each one costs the
    /// memory of a picture, and the first frame waits until all have work, so
    /// one is best for a preview. [`Player::set_threads`] changes the number.
    pub fn open_with_threads(path: &str, threads: usize) -> Result<Self> {
        Player::from_opened(container::open_path(path)?, threads)
    }

    /// [`Player::open_with_threads`] for a file that is open, such as one that
    /// another program shares without its path.
    pub fn from_file(file: std::fs::File, threads: usize) -> Result<Self> {
        Player::from_opened(container::open_file(file)?, threads)
    }

    /// Open a media file already in memory.
    pub fn from_bytes(data: Vec<u8>) -> Result<Self> {
        Player::from_bytes_with_threads(data, default_threads())
    }

    /// [`Player::open_with_threads`] for a file in memory.
    pub fn from_bytes_with_threads(data: Vec<u8>, threads: usize) -> Result<Self> {
        Player::from_opened(container::open_bytes(data)?, threads)
    }

    fn from_opened(opened: Opened, threads: usize) -> Result<Self> {
        let video = match opened.video {
            Some(plan) => Some(VideoState::new(plan, threads)?),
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
            audio_problem: opened.audio_problem,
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

    /// Why there is no audio, if the file has some that cannot be decoded. The
    /// video plays without it.
    pub fn audio_problem(&self) -> Option<&str> {
        self.audio_problem.as_deref()
    }

    /// Next displayed video frame in presentation order, or `None` at the end.
    pub fn next_video_frame(&mut self) -> Result<Option<VideoFrame>> {
        let Some(video) = self.video.as_mut() else {
            return Ok(None);
        };
        video.next(&mut self.container)
    }

    /// How many pictures could not be decoded so far, and are missing between
    /// the frames.
    pub fn lost_pictures(&self) -> usize {
        self.video.as_ref().map_or(0, |video| video.lost)
    }

    /// How many samples of audio could not be decoded so far, and are silent.
    pub fn lost_audio(&self) -> usize {
        self.audio.as_ref().map_or(0, |audio| audio.lost)
    }

    /// Changes the number of threads for video. The frames go on where they
    /// were, but those since the last keyframe are decoded once more.
    pub fn set_threads(&mut self, threads: usize) -> Result<()> {
        match self.video.as_mut() {
            Some(video) => video.set_threads(&mut self.container, threads.max(1)),
            None => Ok(()),
        }
    }

    /// Decode up to `max_frames` audio frames per channel and return them as
    /// one chunk, or `None` at the end of the audio stream.
    pub fn next_audio(&mut self, max_frames: usize) -> Result<Option<AudioChunk>> {
        let Some(audio) = self.audio.as_mut() else {
            return Ok(None);
        };
        audio.next(&mut self.container, max_frames)
    }

    /// Seek to `pts_ns` (presentation time).  Video restarts from the nearest
    /// earlier keyframe, and audio from a few packets before it.
    pub fn seek(&mut self, pts_ns: i64) -> Result<()> {
        let target = pts_ns.max(0);
        if let Some(video) = self.video.as_mut() {
            video.shown = None;
            video.seek(&mut self.container, target)?;
        }
        self.seek_audio(target)
    }

    /// Like [`Player::seek`], for the audio alone. The next video frame stays the
    /// same.
    pub fn seek_audio(&mut self, pts_ns: i64) -> Result<()> {
        match self.audio.as_mut() {
            Some(audio) => audio.seek(pts_ns.max(0)),
            None => Ok(()),
        }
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
            // Files without a list of keyframes claim that all samples are.
            if is_sync && codec_id == "vp9" {
                let data = container.video_sample(sample.source_index)?;
                return Ok(vp9_keyframe(&data));
            }
            Ok(is_sync)
        }
        Container::Mkv(movie) => {
            Ok(movie.places().get(sample.source_index).map_or(true, |place| place.keyframe))
        }
        Container::Wav => Ok(false),
    }
}

/// Whether a VP9 packet starts with a keyframe, by its uncompressed header.
fn vp9_keyframe(data: &[u8]) -> bool {
    let mut bits = BitReader::new(data);
    let mut key = || {
        let marker = bits.read(2)?;
        // Its low bit is first. Profile 3 has a reserved bit after it.
        let profile = bits.read(1)? | bits.read(1)? << 1;
        if profile == 3 {
            bits.read(1)?;
        }
        let show_existing_frame = bits.read(1)?;
        let frame_type = bits.read(1)?;
        Some(marker == 2 && show_existing_frame == 0 && frame_type == 0)
    };
    key().unwrap_or(false)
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
    fn only_sound_times_move_packets() {
        let starts = |times_ms: &[i64]| {
            let sample = |(source_index, &ms): (usize, &i64)| AudioSample {
                source_index,
                time_ns: ms * 1_000_000,
                size: 100,
                discard_padding_ns: 0,
            };
            packet_starts(&AudioPlan {
                codec: AudioCodecKind::Mp3,
                sample_rate: 48_000,
                channels: 2,
                frames_per_sample: 1152,
                samples: times_ms.iter().enumerate().map(sample).collect(),
                skip_frames: 0,
                limit_frames: None,
                pcm: None,
            })
        };
        let usual = [0, 1152, 2304, 3456];
        // One packet has 24 ms.
        assert_eq!(starts(&[7, 31, 55, 79]), usual);
        assert_eq!(starts(&[0, 23, 49, 71]), usual);
        assert_eq!(starts(&[0, 24, 1048, 1072]), [0, 1152, 50_304, 51_456]);
        // No times at all, or absurd ones, be it at the end or before.
        assert_eq!(starts(&[0, 0, 0, 0]), usual);
        let year = 365 * 24 * 3_600_000;
        assert_eq!(starts(&[0, 24, 48, year]), usual);
        assert_eq!(starts(&[0, year, 48, 72]), usual);
        assert_eq!(starts(&[0, -year, 48, 72]), usual);
        assert!(starts(&[]).is_empty());
    }

    #[test]
    fn bit_reader_reads_msb_first() {
        let mut bits = BitReader::new(&[0b1011_0100]);
        assert_eq!(bits.read(3), Some(0b101));
        assert_eq!(bits.read(5), Some(0b10100));
        assert_eq!(bits.read(1), None);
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
        let (w, h, d90) = rotate_rgba_cw(src.clone(), 2, 3, 90);
        assert_eq!((w, h), (3, 2));
        assert_eq!(labels(w, h, &d90), vec![5, 3, 1, 6, 4, 2]);
        let (w, h, d180) = rotate_rgba_cw(src.clone(), 2, 3, 180);
        assert_eq!((w, h), (2, 3));
        assert_eq!(labels(w, h, &d180), vec![6, 5, 4, 3, 2, 1]);
        let (w, h, d270) = rotate_rgba_cw(src.clone(), 2, 3, 270);
        assert_eq!((w, h), (3, 2));
        assert_eq!(labels(w, h, &d270), vec![2, 4, 6, 1, 3, 5]);
        let (w, h, d0) = rotate_rgba_cw(src.clone(), 2, 3, 0);
        assert_eq!((w, h), (2, 3));
        assert_eq!(labels(w, h, &d0), vec![1, 2, 3, 4, 5, 6]);
    }
}
