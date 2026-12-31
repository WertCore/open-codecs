//! Native Android playback engine: decode, pace, render to an `ANativeWindow`
//! and play PCM through AAudio directly from a Rust thread.
//!
//! Kotlin only hands over the opened [`PlaybackHandle`] and a `Surface`; after
//! that there are no per-frame JNI calls, no Java byte arrays, no `Bitmap` and
//! no `Canvas`.  The playback thread converts decoded frames straight into the
//! locked window buffer (at the video's coded size; SurfaceFlinger scales and
//! rotates the buffer while compositing) and writes PCM16 to AAudio.
//!
//! UI commands (`play`, `pause`, `seek`, surface attach/detach) and polled
//! events (progress, play state, end, error) cross the JNI boundary only on
//! user/lifecycle events and a small main-thread poll.

#![cfg(target_os = "android")]

use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use oc_player::{AudioChunk, MediaInfo, Player, VideoFrame};

use crate::grade::{window_space, write_pixels, Pixels};
use crate::playback::PlaybackHandle;
use crate::video_edit::{apply_geometry_upright, geometry_dims, RenderConfig};

/// Longest RGBA edge converted for the screen (matches the old Kotlin cap).
const MAX_DIM: usize = 1920;
/// Re-sync the playback clock when a frame is further behind than this.
const LATE_DROP_NS: i64 = 300_000_000;
const AUDIO_CHUNK_FRAMES: usize = 2048;
/// Audio is written this far ahead of the picture, as much as the stream takes,
/// so that a picture that takes long to decode does not interrupt the sound.
const AUDIO_AHEAD_NS: i64 = 100_000_000;
/// Longest sleep between two looks at the audio stream while a picture stays on
/// screen: its buffer holds a fifth of a second.
const AUDIO_REFILL: Duration = Duration::from_millis(60);
const AUDIO_WOULD_BLOCK: i32 = -884;

pub const EVENT_STATE_CHANGED: u32 = 1;
pub const EVENT_PLAYING: u32 = 2;
pub const EVENT_ENDED: u32 = 4;
pub const EVENT_ERROR: u32 = 8;

// ---------------------------------------------------------------------
// Android NDK FFI (hand-rolled, zero external crates)

#[repr(C)]
struct ANativeWindow {
    _private: [u8; 0],
}

#[repr(C)]
struct ANativeWindowBuffer {
    width: i32,
    height: i32,
    stride: i32,
    format: i32,
    bits: *mut c_void,
    reserved: [u32; 6],
}

#[repr(C)]
struct ARect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

const WINDOW_FORMAT_RGBA_8888: i32 = 1;
const WINDOW_FORMAT_RGBA_1010102: i32 = 43;
const TRANSFORM_IDENTITY: i32 = 0x00;
const TRANSFORM_ROTATE_90: i32 = 0x04;
const TRANSFORM_ROTATE_180: i32 = 0x03;
const TRANSFORM_ROTATE_270: i32 = 0x07;

#[link(name = "android")]
extern "C" {
    fn ANativeWindow_fromSurface(env: *mut c_void, surface: *mut c_void) -> *mut ANativeWindow;
    fn ANativeWindow_release(window: *mut ANativeWindow);
    fn ANativeWindow_setBuffersGeometry(
        window: *mut ANativeWindow,
        width: i32,
        height: i32,
        format: i32,
    ) -> i32;
    fn ANativeWindow_lock(
        window: *mut ANativeWindow,
        out_buffer: *mut ANativeWindowBuffer,
        in_out_dirty_bounds: *mut ARect,
    ) -> i32;
    fn ANativeWindow_unlockAndPost(window: *mut ANativeWindow) -> i32;
}

#[link(name = "nativewindow")]
extern "C" {
    fn ANativeWindow_setBuffersTransform(window: *mut ANativeWindow, transform: i32) -> i32;
}

extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

/// `ANativeWindow_setBuffersDataSpace` came with Android 9, and this library also
/// loads before that.
fn set_data_space(window: &Window, space: i32) -> bool {
    type SetDataSpace = unsafe extern "C" fn(*mut ANativeWindow, i32) -> i32;
    static FOUND: std::sync::OnceLock<Option<SetDataSpace>> = std::sync::OnceLock::new();
    let found = FOUND.get_or_init(|| {
        const RTLD_NOW: c_int = 2;
        // SAFETY: the names end with a zero, the library is loaded already and
        // stays so, and the type is that of the function in its header.
        unsafe {
            let library = dlopen(b"libnativewindow.so\0".as_ptr() as *const c_char, RTLD_NOW);
            if library.is_null() {
                return None;
            }
            let symbol = dlsym(library, b"ANativeWindow_setBuffersDataSpace\0".as_ptr() as *const c_char);
            (!symbol.is_null()).then(|| std::mem::transmute::<*mut c_void, SetDataSpace>(symbol))
        }
    });
    match found {
        // SAFETY: the window is alive as long as its wrapper.
        Some(set) => unsafe { set(window.raw, space) == 0 },
        None => space == 0,
    }
}

#[repr(C)]
struct AAudioStreamBuilder {
    _private: [u8; 0],
}

#[repr(C)]
struct AAudioStream {
    _private: [u8; 0],
}

const AAUDIO_OK: i32 = 0;
const AAUDIO_DIRECTION_OUTPUT: i32 = 0;
const AAUDIO_FORMAT_PCM_I16: i32 = 1;
const AAUDIO_SHARING_MODE_SHARED: i32 = 1;
const AAUDIO_PERFORMANCE_MODE_NONE: i32 = 10;

const AAUDIO_STATE_UNKNOWN: i32 = 0;
const AAUDIO_STATE_OPEN: i32 = 1;
const AAUDIO_STATE_STARTING: i32 = 2;
const AAUDIO_STATE_STARTED: i32 = 3;
const AAUDIO_STATE_PAUSING: i32 = 4;
const AAUDIO_STATE_PAUSED: i32 = 5;
const AAUDIO_STATE_FLUSHING: i32 = 6;
const AAUDIO_STATE_FLUSHED: i32 = 7;
const AAUDIO_STATE_STOPPING: i32 = 8;
const AAUDIO_STATE_STOPPED: i32 = 9;
const AAUDIO_STATE_CLOSED: i32 = 11;
const AAUDIO_STATE_DISCONNECTED: i32 = 12;

#[link(name = "aaudio")]
extern "C" {
    fn AAudio_createStreamBuilder(builder: *mut *mut AAudioStreamBuilder) -> i32;
    fn AAudioStreamBuilder_setDirection(builder: *mut AAudioStreamBuilder, direction: i32);
    fn AAudioStreamBuilder_setSampleRate(builder: *mut AAudioStreamBuilder, sample_rate: i32);
    fn AAudioStreamBuilder_setChannelCount(builder: *mut AAudioStreamBuilder, channel_count: i32);
    fn AAudioStreamBuilder_setFormat(builder: *mut AAudioStreamBuilder, format: i32);
    fn AAudioStreamBuilder_setSharingMode(builder: *mut AAudioStreamBuilder, sharing_mode: i32);
    fn AAudioStreamBuilder_setPerformanceMode(
        builder: *mut AAudioStreamBuilder,
        performance_mode: i32,
    );
    fn AAudioStreamBuilder_setBufferCapacityInFrames(
        builder: *mut AAudioStreamBuilder,
        capacity: i32,
    );
    fn AAudioStreamBuilder_openStream(
        builder: *mut AAudioStreamBuilder,
        stream: *mut *mut AAudioStream,
    ) -> i32;
    fn AAudioStreamBuilder_delete(builder: *mut AAudioStreamBuilder);
    fn AAudioStream_close(stream: *mut AAudioStream) -> i32;
    fn AAudioStream_requestStart(stream: *mut AAudioStream) -> i32;
    fn AAudioStream_requestPause(stream: *mut AAudioStream) -> i32;
    fn AAudioStream_requestFlush(stream: *mut AAudioStream) -> i32;
    fn AAudioStream_write(
        stream: *mut AAudioStream,
        buffer: *const c_void,
        num_frames: i32,
        timeout_ns: i64,
    ) -> i32;
    fn AAudioStream_getState(stream: *mut AAudioStream) -> i32;
    fn AAudioStream_waitForStateChange(
        stream: *mut AAudioStream,
        input_state: i32,
        next_state: *mut i32,
        timeout_ns: i64,
    ) -> i32;
    fn AAudioStream_getSampleRate(stream: *mut AAudioStream) -> i32;
    fn AAudioStream_getChannelCount(stream: *mut AAudioStream) -> i32;
}

#[link(name = "log")]
extern "C" {
    fn __android_log_print(priority: c_int, tag: *const c_char, format: *const c_char, ...) -> c_int;
}

fn log_line(priority: c_int, message: &str) {
    if let (Ok(tag), Ok(fmt)) = (CString::new("ocplayer"), CString::new("%s")) {
        let text = CString::new(message.replace('\0', " ")).unwrap_or_else(|_| CString::new("").unwrap());
        unsafe {
            __android_log_print(priority, tag.as_ptr(), fmt.as_ptr(), text.as_ptr());
        }
    }
}

// ---------------------------------------------------------------------
// Window and audio wrappers

/// Owned reference to an `ANativeWindow` created from a Java `Surface`.
pub(crate) struct Window {
    raw: *mut ANativeWindow,
}

// The window is only used on the playback thread (commands hand ownership
// over through the shared control mutex).
unsafe impl Send for Window {}

impl Drop for Window {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ANativeWindow_release(self.raw) };
        }
    }
}

/// Acquire an `ANativeWindow` from a Java `Surface` object (null = none).
pub(crate) unsafe fn window_from_surface(
    env: *mut c_void,
    surface: *mut c_void,
) -> Option<Window> {
    if surface.is_null() {
        return None;
    }
    let raw = ANativeWindow_fromSurface(env, surface);
    if raw.is_null() {
        None
    } else {
        Some(Window { raw })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct WindowConfig {
    width: usize,
    height: usize,
    transform: i32,
    /// The data space of an HDR buffer, and 0 for SDR.
    space: i32,
}

fn transform_of(rotation: u16) -> i32 {
    match rotation % 360 {
        90 => TRANSFORM_ROTATE_90,
        180 => TRANSFORM_ROTATE_180,
        270 => TRANSFORM_ROTATE_270,
        _ => TRANSFORM_IDENTITY,
    }
}

/// Convert a frame straight into the window's next buffer and post it.
///
/// Without editor geometry the buffer stays in coded orientation (capped at
/// the preview dimension) and SurfaceFlinger rotates/scales it through the
/// window transform.  With editor geometry (turns, flip, aspect crop) the
/// colour pass and geometry are applied in software and the buffer is
/// presented upright with an identity transform.  The colour look is always
/// applied before container rotation, matching the export pipeline.
///
/// HDR video goes to the screen with ten bits, its own curve and a data space
/// that says so, if the screen has the curve among `hdr_types`; the system
/// adapts it to the light that the screen has. Everywhere else it is mapped to
/// SDR here. A window that refuses HDR takes its type out of `hdr_types`.
///
/// Returns the presentation-orientation display dimensions on success.
fn present(
    window: &mut Window,
    config: &mut Option<WindowConfig>,
    frame: &VideoFrame,
    render: &RenderConfig,
    hdr_types: &mut u32,
) -> Option<(u32, u32)> {
    if let Some(space) = window_space(frame.frame.info.color, *hdr_types) {
        if let Some(size) = present_as(window, config, frame, render, space) {
            return Some(size);
        }
        log_line(5, "the window does not take HDR; showing SDR");
        *hdr_types = 0;
        *config = None;
    }
    present_as(window, config, frame, render, 0)
}

fn present_as(
    window: &mut Window,
    config: &mut Option<WindowConfig>,
    frame: &VideoFrame,
    render: &RenderConfig,
    space: i32,
) -> Option<(u32, u32)> {
    let max_dim = if render.max_dim == 0 {
        MAX_DIM
    } else {
        (render.max_dim as usize).clamp(64, MAX_DIM)
    };
    let (src_w, src_h) = frame.rgba_near_unrotated_size(max_dim);
    if src_w == 0 || src_h == 0 {
        return None;
    }
    let geom_active = render.geometry_active();
    let display_dims = geometry_dims(src_w, src_h, frame.rotation, render);
    if display_dims.0 == 0 || display_dims.1 == 0 {
        return None;
    }
    // SDR without a look has a faster way.
    let plain = space == 0 && !render.look_active();
    let write = |out: &mut [u8], stride: usize| {
        if plain {
            frame.write_rgba_near_unrotated(max_dim, out, stride);
            return;
        }
        let smaller = oc_player::reduced(&frame.frame, max_dim);
        let pixels = if space == 0 { Pixels::Rgba8 } else { Pixels::Rgb10 };
        write_pixels(smaller.as_ref().unwrap_or(&frame.frame), render, pixels, out, stride);
    };
    let turned = geom_active.then(|| {
        let mut pixels = vec![0u8; src_w * src_h * 4];
        write(&mut pixels, src_w * 4);
        apply_geometry_upright(pixels, src_w, src_h, frame.rotation, render)
    });

    let (width, height) = turned.as_ref().map_or((src_w, src_h), |(w, h, _)| (*w, *h));
    let want = WindowConfig {
        width,
        height,
        transform: if geom_active { TRANSFORM_IDENTITY } else { transform_of(frame.rotation) },
        space,
    };
    if *config != Some(want) {
        let format = if space == 0 { WINDOW_FORMAT_RGBA_8888 } else { WINDOW_FORMAT_RGBA_1010102 };
        let geom = unsafe { ANativeWindow_setBuffersGeometry(window.raw, width as i32, height as i32, format) };
        if geom != 0 {
            log_line(6, &format!("setBuffersGeometry failed: {geom}"));
            return None;
        }
        if !set_data_space(window, space) {
            log_line(5, &format!("setBuffersDataSpace failed: {space:#x}"));
            return None;
        }
        let tr = unsafe { ANativeWindow_setBuffersTransform(window.raw, want.transform) };
        if tr != 0 {
            log_line(6, &format!("setBuffersTransform failed: {tr}"));
            return None;
        }
        *config = Some(want);
    }
    let mut buffer = ANativeWindowBuffer {
        width: 0,
        height: 0,
        stride: 0,
        format: 0,
        bits: std::ptr::null_mut(),
        reserved: [0; 6],
    };
    let lock = unsafe { ANativeWindow_lock(window.raw, &mut buffer, std::ptr::null_mut()) };
    if lock != 0 {
        log_line(6, &format!("ANativeWindow_lock failed: {lock}"));
        return None;
    }
    let format = if space == 0 { WINDOW_FORMAT_RGBA_8888 } else { WINDOW_FORMAT_RGBA_1010102 };
    let written = !buffer.bits.is_null()
        && buffer.format == format
        && (buffer.width as usize) >= width
        && (buffer.height as usize) >= height
        && (buffer.stride as usize) >= width;
    if written {
        // Pixels have four bytes in both formats.
        let stride = buffer.stride as usize * 4;
        let dst = unsafe { std::slice::from_raw_parts_mut(buffer.bits as *mut u8, stride * height) };
        match &turned {
            Some((_, _, pixels)) => {
                for (to, from) in dst.chunks_mut(stride).zip(pixels.chunks_exact(width * 4)) {
                    to[..width * 4].copy_from_slice(from);
                }
            }
            None => write(dst, stride),
        }
    }
    let post = unsafe { ANativeWindow_unlockAndPost(window.raw) };
    if post != 0 {
        log_line(6, &format!("ANativeWindow_unlockAndPost failed: {post}"));
        return None;
    }
    written.then_some((display_dims.0 as u32, display_dims.1 as u32))
}

struct AudioOut {
    stream: *mut AAudioStream,
    rate: i32,
    channels: usize,
}

unsafe impl Send for AudioOut {}

impl Drop for AudioOut {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            unsafe {
                AAudioStream_close(self.stream);
            }
        }
    }
}

impl AudioOut {
    fn open(info: &MediaInfo) -> Option<AudioOut> {
        let audio = info.audio.as_ref()?;
        let sample_rate = audio.sample_rate as i32;
        let channels = audio.channels as i32;
        if sample_rate <= 0 || channels <= 0 || channels > 8 {
            return None;
        }
        unsafe {
            let mut builder: *mut AAudioStreamBuilder = std::ptr::null_mut();
            if AAudio_createStreamBuilder(&mut builder) != AAUDIO_OK || builder.is_null() {
                return None;
            }
            AAudioStreamBuilder_setDirection(builder, AAUDIO_DIRECTION_OUTPUT);
            AAudioStreamBuilder_setFormat(builder, AAUDIO_FORMAT_PCM_I16);
            AAudioStreamBuilder_setSampleRate(builder, sample_rate);
            AAudioStreamBuilder_setChannelCount(builder, channels);
            AAudioStreamBuilder_setSharingMode(builder, AAUDIO_SHARING_MODE_SHARED);
            AAudioStreamBuilder_setPerformanceMode(builder, AAUDIO_PERFORMANCE_MODE_NONE);
            let capacity = ((sample_rate / 5).max(2048)) as i32;
            AAudioStreamBuilder_setBufferCapacityInFrames(builder, capacity);
            let mut stream: *mut AAudioStream = std::ptr::null_mut();
            let res = AAudioStreamBuilder_openStream(builder, &mut stream);
            AAudioStreamBuilder_delete(builder);
            if res != AAUDIO_OK || stream.is_null() {
                log_line(5, &format!("AAudio open failed: {res}"));
                return None;
            }
            let actual_rate = AAudioStream_getSampleRate(stream);
            let actual_channels = AAudioStream_getChannelCount(stream);
            if actual_channels != channels || actual_rate <= 0 {
                log_line(
                    5,
                    &format!(
                        "AAudio layout mismatch: wanted {channels}ch@{sample_rate}, got {actual_channels}ch@{actual_rate}"
                    ),
                );
                AAudioStream_close(stream);
                return None;
            }
            Some(AudioOut {
                stream,
                rate: actual_rate,
                channels: channels as usize,
            })
        }
    }

    fn state(&self) -> i32 {
        unsafe { AAudioStream_getState(self.stream) }
    }

    fn wait_for_state(&self, target: i32, timeout: Duration) -> bool {
        let started = Instant::now();
        let mut state = self.state();
        while state != target {
            if state == AAUDIO_STATE_CLOSED || state == AAUDIO_STATE_DISCONNECTED {
                return false;
            }
            let elapsed = started.elapsed();
            if elapsed >= timeout {
                return false;
            }
            let remaining = timeout - elapsed;
            let timeout_ns = remaining.as_nanos().min(i64::MAX as u128) as i64;
            let mut next: i32 = AAUDIO_STATE_UNKNOWN;
            let res = unsafe {
                AAudioStream_waitForStateChange(self.stream, state, &mut next, timeout_ns)
            };
            if res != AAUDIO_OK {
                let now = self.state();
                if now == target {
                    return true;
                }
                if now == state {
                    return false;
                }
                state = now;
            } else if next != AAUDIO_STATE_UNKNOWN {
                state = next;
            } else {
                state = self.state();
            }
        }
        true
    }

    fn start(&mut self) {
        let state = self.state();
        match state {
            AAUDIO_STATE_STARTED | AAUDIO_STATE_STARTING => {}
            AAUDIO_STATE_PAUSING => {
                if self.wait_for_state(AAUDIO_STATE_PAUSED, Duration::from_millis(100)) {
                    unsafe {
                        AAudioStream_requestStart(self.stream);
                    }
                }
            }
            AAUDIO_STATE_OPEN
            | AAUDIO_STATE_PAUSED
            | AAUDIO_STATE_STOPPED
            | AAUDIO_STATE_FLUSHED
            | AAUDIO_STATE_FLUSHING => {
                let res = unsafe { AAudioStream_requestStart(self.stream) };
                if res != AAUDIO_OK {
                    log_line(5, &format!("AAudio requestStart failed: {res} (state {state})"));
                }
            }
            AAUDIO_STATE_STOPPING => {
                if self.wait_for_state(AAUDIO_STATE_STOPPED, Duration::from_millis(100)) {
                    let res = unsafe { AAudioStream_requestStart(self.stream) };
                    if res != AAUDIO_OK {
                        log_line(5, &format!("AAudio requestStart after stop failed: {res}"));
                    }
                }
            }
            AAUDIO_STATE_CLOSED | AAUDIO_STATE_DISCONNECTED => {}
            _ => {
                let res = unsafe { AAudioStream_requestStart(self.stream) };
                if res != AAUDIO_OK {
                    log_line(5, &format!("AAudio requestStart failed: {res} (state {state})"));
                }
            }
        }
    }

    fn pause(&mut self) {
        let state = self.state();
        if state == AAUDIO_STATE_STARTED || state == AAUDIO_STATE_STARTING {
            let res = unsafe { AAudioStream_requestPause(self.stream) };
            if res != AAUDIO_OK {
                log_line(5, &format!("AAudio requestPause failed: {res}"));
            }
        }
    }

    /// Pause if needed, discard queued audio, then restart when `resume`.
    fn flush(&mut self, resume: bool) {
        let mut state = self.state();
        if state == AAUDIO_STATE_STARTED
            || state == AAUDIO_STATE_STARTING
            || state == AAUDIO_STATE_PAUSING
        {
            if state != AAUDIO_STATE_PAUSING {
                unsafe {
                    AAudioStream_requestPause(self.stream);
                }
            }
            self.wait_for_state(AAUDIO_STATE_PAUSED, Duration::from_millis(200));
            state = self.state();
        }
        if state == AAUDIO_STATE_OPEN
            || state == AAUDIO_STATE_PAUSED
            || state == AAUDIO_STATE_STOPPED
            || state == AAUDIO_STATE_FLUSHED
        {
            let res = unsafe { AAudioStream_requestFlush(self.stream) };
            if res == AAUDIO_OK {
                self.wait_for_state(AAUDIO_STATE_FLUSHED, Duration::from_millis(200));
            } else {
                log_line(5, &format!("AAudio requestFlush failed: {res} (state {state})"));
            }
        } else if state == AAUDIO_STATE_FLUSHING {
            self.wait_for_state(AAUDIO_STATE_FLUSHED, Duration::from_millis(200));
        }
        if resume {
            self.start();
        } else if self.state() == AAUDIO_STATE_STARTED || self.state() == AAUDIO_STATE_STARTING {
            // A seek while paused may have paused at the top; stay paused.
            unsafe {
                AAudioStream_requestPause(self.stream);
            }
        }
    }
}

struct PendingAudio {
    samples: Vec<i16>,
    frames: usize,
    offset: usize,
    channels: usize,
    end_pts_ns: i64,
}

struct AudioPlayer {
    out: Option<AudioOut>,
    pending: Option<PendingAudio>,
    /// Presentation time of the next chunk to fetch / end of the last
    /// written chunk; `i64::MIN` before any chunk.
    pts_ns: i64,
    eos: bool,
    failed: bool,
    channels: usize,
    rate: i32,
}

impl AudioPlayer {
    fn new(out: Option<AudioOut>) -> AudioPlayer {
        let channels = out.as_ref().map(|o| o.channels).unwrap_or(0);
        let rate = out.as_ref().map(|o| o.rate).unwrap_or(0);
        AudioPlayer {
            out,
            pending: None,
            pts_ns: i64::MIN,
            eos: false,
            failed: false,
            channels,
            rate,
        }
    }

    fn has_output(&self) -> bool {
        self.out.is_some() && !self.failed
    }

    fn start(&mut self) {
        if let Some(out) = self.out.as_mut() {
            out.start();
        }
    }

    fn pause(&mut self) {
        if let Some(out) = self.out.as_mut() {
            out.pause();
        }
    }

    fn flush(&mut self, resume: bool) {
        if let Some(out) = self.out.as_mut() {
            out.flush(resume);
        }
        self.pending = None;
        self.pts_ns = i64::MIN;
        self.eos = false;
    }

    fn write_pending(&mut self) -> WriteStatus {
        let Some(out) = self.out.as_mut() else {
            return WriteStatus::Failed;
        };
        let Some(pending) = self.pending.as_mut() else {
            return WriteStatus::Complete;
        };
        loop {
            let left = pending.frames.saturating_sub(pending.offset);
            if left == 0 {
                return WriteStatus::Complete;
            }
            let ptr = unsafe {
                pending
                    .samples
                    .as_ptr()
                    .add(pending.offset * pending.channels) as *const c_void
            };
            let written = unsafe { AAudioStream_write(out.stream, ptr, left as i32, 0) };
            if written > 0 {
                pending.offset += written as usize;
                if pending.offset >= pending.frames {
                    return WriteStatus::Complete;
                }
                continue;
            }
            if written == 0 || written == AUDIO_WOULD_BLOCK {
                return WriteStatus::Partial;
            }
            log_line(5, &format!("AAudio write failed: {written}"));
            return WriteStatus::Failed;
        }
    }

    /// Pump audio covering presentation time up to `until_ns` (or one chunk
    /// when `one_chunk` is set for audio-only media), restricted to the trim
    /// range `[trim_start, trim_end)` and scaled by `gain`.  Returns true
    /// when any audio was pending/fetched, false when the audio stream ended.
    fn pump(
        &mut self,
        player: &mut Player,
        until_ns: i64,
        one_chunk: bool,
        trim_start: i64,
        trim_end: i64,
        gain: f32,
    ) -> Result<bool, String> {
        if !self.has_output() {
            return Ok(false);
        }
        let mut saw_any = false;
        loop {
            if self.pending.is_some() {
                saw_any = true;
                match self.write_pending() {
                    WriteStatus::Complete => {
                        if let Some(done) = self.pending.take() {
                            self.pts_ns = done.end_pts_ns;
                        }
                        if one_chunk {
                            break;
                        }
                        continue;
                    }
                    WriteStatus::Partial => break,
                    WriteStatus::Failed => {
                        self.pending = None;
                        self.failed = true;
                        return Ok(true); // keep video going silently
                    }
                }
            }
            if self.eos {
                return Ok(false);
            }
            if self.pts_ns != i64::MIN && self.pts_ns >= until_ns {
                break;
            }
            if self.pts_ns != i64::MIN && self.pts_ns >= trim_end {
                self.eos = true;
                break;
            }
            match player.next_audio(AUDIO_CHUNK_FRAMES) {
                Ok(Some(chunk)) => {
                    let chunk_end = chunk.pts_ns.saturating_add(frame_pts_ns(&chunk));
                    if chunk_end <= trim_start {
                        // Entirely before the trim range.
                        continue;
                    }
                    if chunk.pts_ns >= trim_end {
                        self.eos = true;
                        break;
                    }
                    saw_any = true;
                    if self.pts_ns == i64::MIN {
                        self.pts_ns = chunk.pts_ns;
                    }
                    let channels = self.channels.max(1);
                    let rate = self.rate.max(1) as i64;
                    let mut samples = convert_samples(&chunk, self.channels, self.rate as u32, gain);
                    let mut total_frames = samples.len() / channels;
                    let mut end_pts_ns = chunk_end;
                    // Trim the chunk sample-accurately at the range boundaries.
                    if chunk.pts_ns < trim_start {
                        let delta = trim_start.saturating_sub(chunk.pts_ns);
                        let skip = ((delta as i128 * rate as i128 + 999_999_999) / 1_000_000_000)
                            .min(total_frames as i128) as usize;
                        if skip >= total_frames {
                            continue;
                        }
                        samples.drain(..skip * channels);
                        total_frames -= skip;
                    }
                    if chunk_end > trim_end {
                        let allowed = (trim_end.saturating_sub(chunk.pts_ns) as i128 * rate as i128
                            / 1_000_000_000)
                            .clamp(0, total_frames as i128) as usize;
                        if allowed == 0 {
                            self.eos = true;
                            break;
                        }
                        samples.truncate(allowed * channels);
                        total_frames = allowed;
                        end_pts_ns = chunk.pts_ns.saturating_add(
                            (total_frames as i128 * 1_000_000_000 / rate as i128) as i64,
                        );
                    }
                    let frames = total_frames;
                    self.pending = Some(PendingAudio {
                        samples,
                        frames,
                        offset: 0,
                        channels: self.channels,
                        end_pts_ns,
                    });
                }
                Ok(None) => {
                    self.eos = true;
                    return Ok(saw_any);
                }
                Err(e) => return Err(e.to_string()),
            }
        }
        Ok(saw_any)
    }
}

enum WriteStatus {
    Complete,
    Partial,
    Failed,
}

fn frame_pts_ns(chunk: &AudioChunk) -> i64 {
    let rate = chunk.sample_rate.max(1) as i128;
    let ns = chunk.frames() as i128 * 1_000_000_000i128 / rate;
    ns.min(i64::MAX as i128) as i64
}

/// Convert interleaved f32 samples to interleaved i16 at the stream's channel
/// count and rate (linear interpolation only when the rate differs), applying
/// `gain` (preview volume; 0 mutes).
fn convert_samples(chunk: &AudioChunk, out_channels: usize, out_rate: u32, gain: f32) -> Vec<i16> {
    let src_channels = chunk.channels.max(1) as usize;
    if out_channels == 0 {
        return Vec::new();
    }
    let gain = if gain.is_finite() { gain.max(0.0) } else { 1.0 };
    let to_i16 = |sample: f32| -> i16 { ((sample * gain).clamp(-1.0, 1.0) * 32767.0).round() as i16 };
    if chunk.sample_rate == out_rate || chunk.sample_rate == 0 || out_rate == 0 {
        let mut out = Vec::with_capacity(chunk.samples.len() * out_channels / src_channels.max(1));
        for frame in chunk.samples.chunks_exact(src_channels) {
            for channel in 0..out_channels {
                let sample = frame.get(channel).copied().unwrap_or(0.0);
                out.push(to_i16(sample));
            }
        }
        return out;
    }
    let src_frames = chunk.samples.len() / src_channels;
    if src_frames == 0 {
        return Vec::new();
    }
    let ratio = out_rate as f64 / chunk.sample_rate as f64;
    let out_frames = ((src_frames as f64) * ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_frames * out_channels);
    for i in 0..out_frames {
        let pos = i as f64 / ratio;
        let i0 = (pos.floor() as usize).min(src_frames - 1);
        let i1 = (i0 + 1).min(src_frames - 1);
        let frac = (pos - i0 as f64) as f32;
        for channel in 0..out_channels {
            let s0 = chunk
                .samples
                .get(i0 * src_channels + channel.min(src_channels - 1))
                .copied()
                .unwrap_or(0.0);
            let s1 = chunk
                .samples
                .get(i1 * src_channels + channel.min(src_channels - 1))
                .copied()
                .unwrap_or(0.0);
            out.push(to_i16(s0 + (s1 - s0) * frac));
        }
    }
    out
}

// ---------------------------------------------------------------------
// Shared state and playback thread

struct Control {
    playing: bool,
    stop: bool,
    seek: Option<i64>,
    window_cmd: Option<(u64, Option<Window>)>,
    window_seq: u64,
    /// Editor preview state (look, geometry, trim, preview cap).
    render: RenderConfig,
    /// Bumped whenever `render` changes so a paused session redraws.
    render_seq: u64,
    /// Preview volume gain (0 = muted).
    volume: f32,
    /// What the screen shows of HDR; see [`window_space`].
    hdr_types: u32,
}

fn pack_display(width: u32, height: u32) -> u64 {
    ((width as u64) << 32) | (height as u64 & 0xFFFF_FFFF)
}

struct Shared {
    ctl: Mutex<Control>,
    cv: Condvar,
    progress: AtomicI64,
    events: AtomicU32,
    playing: AtomicBool,
    error: Mutex<Option<String>>,
    window_done: AtomicU64,
    /// Presentation-orientation display dimensions packed as (w << 32) | h.
    display: AtomicU64,
}

fn lock_ctl(shared: &Shared) -> MutexGuard<'_, Control> {
    shared.ctl.lock().unwrap_or_else(|e| e.into_inner())
}

impl Shared {
    fn report_error(&self, message: String, was_playing: bool) {
        {
            let mut ctl = lock_ctl(self);
            if was_playing {
                ctl.playing = false;
                self.playing.store(false, Ordering::Release);
            }
        }
        *self.error.lock().unwrap_or_else(|e| e.into_inner()) = Some(message);
        let mut bits = EVENT_ERROR;
        if was_playing {
            bits |= EVENT_STATE_CHANGED;
        }
        self.events.fetch_or(bits, Ordering::Release);
    }

    fn report_ended(&self) {
        {
            let mut ctl = lock_ctl(self);
            ctl.playing = false;
            self.playing.store(false, Ordering::Release);
        }
        self.events
            .fetch_or(EVENT_STATE_CHANGED | EVENT_ENDED, Ordering::Release);
    }
}

/// A running native playback session.  Owns the playback thread, which in turn
/// owns the opened `Player`, the `ANativeWindow` and the AAudio stream.
pub struct NativeSession {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl NativeSession {
    pub(crate) fn start(
        handle: PlaybackHandle,
        surface: Option<Window>,
        play_now: bool,
        loop_video: bool,
    ) -> Result<NativeSession, String> {
        let player = handle.into_player();
        let info = player.info().clone();
        let display = match info.video.as_ref() {
            Some(video) => {
                if video.rotation % 180 == 90 {
                    (video.height, video.width)
                } else {
                    (video.width, video.height)
                }
            }
            None => (0, 0),
        };
        let shared = Arc::new(Shared {
            ctl: Mutex::new(Control {
                playing: play_now,
                stop: false,
                seek: None,
                window_cmd: None,
                window_seq: 0,
                render: RenderConfig::default(),
                render_seq: 0,
                volume: 1.0,
                hdr_types: 0,
            }),
            cv: Condvar::new(),
            progress: AtomicI64::new(i64::MIN),
            events: AtomicU32::new(0),
            playing: AtomicBool::new(play_now),
            error: Mutex::new(None),
            window_done: AtomicU64::new(0),
            display: AtomicU64::new(pack_display(display.0, display.1)),
        });
        let thread_shared = Arc::clone(&shared);
        let base = Instant::now();
        let thread = thread::Builder::new()
            .name("oc-native-player".to_string())
            .spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_session(player, &thread_shared, base, loop_video, surface, play_now);
                }));
                if result.is_err() {
                    thread_shared.report_error(
                        "PLAYBACK_INVALID: native playback thread panicked".to_string(),
                        thread_shared.playing.swap(false, Ordering::AcqRel),
                    );
                    let mut ctl = lock_ctl(&thread_shared);
                    ctl.playing = false;
                }
            })
            .map_err(|e| format!("cannot start playback thread: {e}"))?;
        Ok(NativeSession {
            shared,
            thread: Some(thread),
        })
    }

    pub(crate) fn display_size(&self) -> (u32, u32) {
        let packed = self.shared.display.load(Ordering::Acquire);
        ((packed >> 32) as u32, (packed & 0xFFFF_FFFF) as u32)
    }

    /// Replace the editor preview configuration (look, geometry, trim, preview
    /// dimension cap).  The playback thread applies it to the next frame, or
    /// redraws the last frame immediately while paused.
    pub(crate) fn set_render(&self, bytes: &[u8]) -> Result<(), String> {
        let cfg = RenderConfig::parse(bytes)?;
        {
            let mut ctl = lock_ctl(&self.shared);
            let trim_changed = ctl.render.trim_start_ns != cfg.trim_start_ns
                || ctl.render.trim_end_ns != cfg.trim_end_ns;
            let start = cfg.trim_start_ns;
            ctl.render = cfg;
            ctl.render_seq = ctl.render_seq.wrapping_add(1);
            if trim_changed {
                ctl.seek = Some(start);
            }
        }
        self.shared.cv.notify_all();
        Ok(())
    }

    /// Tells which kinds of HDR the screen shows, for [`window_space`].
    pub(crate) fn set_hdr_types(&self, types: u32) {
        {
            let mut ctl = lock_ctl(&self.shared);
            if ctl.hdr_types == types {
                return;
            }
            ctl.hdr_types = types;
            ctl.render_seq = ctl.render_seq.wrapping_add(1);
        }
        self.shared.cv.notify_all();
    }

    /// Preview gain for the audio path (0 mutes; export uses the mute flag).
    pub(crate) fn set_volume(&self, gain: f32) {
        {
            let mut ctl = lock_ctl(&self.shared);
            ctl.volume = if gain.is_finite() {
                gain.clamp(0.0, 8.0)
            } else {
                1.0
            };
        }
        self.shared.cv.notify_all();
    }

    /// Restrict playback/looping to `[start_ns, end_ns)`; `end_ns` 0 means the
    /// end of the media.
    pub(crate) fn set_trim(&self, start_ns: i64, end_ns: i64) {
        let start = start_ns.max(0);
        let end = end_ns.max(0);
        {
            let mut ctl = lock_ctl(&self.shared);
            let changed = ctl.render.trim_start_ns != start || ctl.render.trim_end_ns != end;
            ctl.render.trim_start_ns = start;
            ctl.render.trim_end_ns = end;
            ctl.render_seq = ctl.render_seq.wrapping_add(1);
            if changed {
                // Restart at the range start so audio/video stay in sync.
                ctl.seek = Some(start);
            }
        }
        self.shared.cv.notify_all();
    }

    pub(crate) fn set_surface(&self, window: Option<Window>) {
        let seq = {
            let mut ctl = lock_ctl(&self.shared);
            ctl.window_seq = ctl.window_seq.wrapping_add(1).max(1);
            let seq = ctl.window_seq;
            // Dropping an older pending Window here releases its ANativeWindow.
            ctl.window_cmd = Some((seq, window));
            seq
        };
        self.shared.cv.notify_all();
        // Wait briefly for the playback thread to take/release the window so
        // SurfaceHolder.destroyed never races an in-flight lock/post.
        let deadline = Instant::now() + Duration::from_millis(250);
        while self.shared.window_done.load(Ordering::Acquire) < seq {
            if Instant::now() >= deadline {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
    }

    pub(crate) fn play(&self) {
        {
            let mut ctl = lock_ctl(&self.shared);
            ctl.playing = true;
            self.shared.playing.store(true, Ordering::Release);
        }
        self.shared.cv.notify_all();
    }

    pub(crate) fn pause(&self) {
        {
            let mut ctl = lock_ctl(&self.shared);
            ctl.playing = false;
            self.shared.playing.store(false, Ordering::Release);
        }
        self.shared.cv.notify_all();
    }

    pub(crate) fn seek(&self, pts_ns: i64) {
        {
            let mut ctl = lock_ctl(&self.shared);
            ctl.seek = Some(pts_ns.max(0));
        }
        self.shared.cv.notify_all();
    }

    pub(crate) fn take_progress(&self) -> i64 {
        self.shared.progress.swap(i64::MIN, Ordering::AcqRel)
    }

    pub(crate) fn take_events(&self) -> i32 {
        let mut bits = self.shared.events.swap(0, Ordering::AcqRel);
        if bits & EVENT_STATE_CHANGED != 0 && self.shared.playing.load(Ordering::Acquire) {
            bits |= EVENT_PLAYING;
        }
        bits as i32
    }

    pub(crate) fn take_error(&self) -> Option<String> {
        self.shared
            .error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }
}

impl Drop for NativeSession {
    fn drop(&mut self) {
        {
            let mut ctl = lock_ctl(&self.shared);
            ctl.stop = true;
        }
        self.shared.cv.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn now_ns(base: Instant) -> i64 {
    base.elapsed().as_nanos().min(i64::MAX as u128) as i64
}

#[allow(clippy::too_many_arguments)]
fn run_session(
    mut player: Player,
    shared: &Shared,
    base: Instant,
    loop_video: bool,
    initial_window: Option<Window>,
    play_now: bool,
) {
    let info = player.info().clone();
    let has_video = info.video.is_some();
    let has_audio = info.audio.is_some();
    let duration_ns = info.duration_ns;
    let mut audio = AudioPlayer::new(if has_audio { AudioOut::open(&info) } else { None });
    let mut active_window = initial_window;
    let mut window_config: Option<WindowConfig> = None;

    let mut thread_playing = play_now;
    let mut clock_start = now_ns(base);
    let mut paused_at = clock_start;
    let mut all_threads = false;
    let mut pending_video: Option<VideoFrame> = None;
    let mut last_frame: Option<VideoFrame> = None;
    let mut needs_preview = !play_now;
    let mut applied_render_seq: u64 = 0;
    let mut redraw = false;
    let mut asked_types: u32 = 0;
    let mut hdr_types: u32 = 0;

    if thread_playing {
        audio.start();
    }

    loop {
        // Pick up commands queued by the UI thread.
        let (stop, window_cmd, seek_req, desired_playing, render, render_seq, volume, wanted_types) = {
            let mut ctl = lock_ctl(shared);
            (
                ctl.stop,
                ctl.window_cmd.take(),
                ctl.seek.take(),
                ctl.playing,
                ctl.render.clone(),
                ctl.render_seq,
                ctl.volume,
                ctl.hdr_types,
            )
        };
        if stop {
            break;
        }
        let trim_requested = render.trim_start_ns > 0 || render.trim_end_ns > 0;
        let trim_start = render.trim_start_ns.max(0);
        let trim_end = if trim_requested {
            render.trim_range(duration_ns).1
        } else {
            i64::MAX
        };
        if wanted_types != asked_types {
            asked_types = wanted_types;
            hdr_types = wanted_types;
        }
        if render_seq != applied_render_seq {
            applied_render_seq = render_seq;
            window_config = None;
            redraw = true;
        }
        if let Some((seq, window)) = window_cmd {
            active_window = window;
            window_config = None;
            shared.window_done.store(seq, Ordering::Release);
            if let (Some(win), Some(frame)) = (active_window.as_mut(), last_frame.as_ref()) {
                if let Some((dw, dh)) = present(win, &mut window_config, frame, &render, &mut hdr_types) {
                    shared.display.store(pack_display(dw, dh), Ordering::Release);
                }
            }
        }
        if let Some(target) = seek_req {
            let target = target.max(0);
            let target = if trim_requested {
                target.clamp(trim_start, trim_end.saturating_sub(1).max(trim_start))
            } else {
                target
            };
            match player.seek(target) {
                Ok(()) => {
                    pending_video = None;
                    needs_preview = !desired_playing;
                    audio.flush(desired_playing);
                    let now = now_ns(base);
                    clock_start = now.saturating_sub(target);
                    paused_at = now;
                    thread_playing = desired_playing;
                }
                Err(e) => {
                    shared.report_error(format!("PLAYBACK_INVALID: {e}"), thread_playing);
                    audio.pause();
                    paused_at = now_ns(base);
                    thread_playing = false;
                }
            }
        }

        // Synchronise pause/resume transitions and keep the clock continuous.
        if thread_playing != desired_playing {
            let now = now_ns(base);
            if desired_playing {
                clock_start = clock_start.saturating_add(now - paused_at);
                paused_at = now;
                thread_playing = true;
                audio.start();
            } else {
                paused_at = now;
                thread_playing = false;
                audio.pause();
            }
        }

        if !thread_playing {
            if has_video && needs_preview {
                needs_preview = false;
                redraw = false;
                match fetch_trimmed_frame(&mut player, trim_start, trim_end, loop_video) {
                    Ok(TrimmedFetch::Frame(frame)) | Ok(TrimmedFetch::Wrapped(frame)) => {
                        shared.progress.store(frame.pts_ns, Ordering::Release);
                        if let Some(win) = active_window.as_mut() {
                            if let Some((dw, dh)) = present(win, &mut window_config, &frame, &render, &mut hdr_types) {
                                shared.display.store(pack_display(dw, dh), Ordering::Release);
                            }
                        }
                        last_frame = Some(frame);
                    }
                    Ok(TrimmedFetch::End) => {}
                    Err(e) => {
                        shared.report_error(format!("PLAYBACK_INVALID: {e}"), false);
                    }
                }
            } else if has_video && redraw {
                redraw = false;
                if let Some(frame) = last_frame.as_ref() {
                    if let Some(win) = active_window.as_mut() {
                        if let Some((dw, dh)) = present(win, &mut window_config, frame, &render, &mut hdr_types) {
                            shared.display.store(pack_display(dw, dh), Ordering::Release);
                        }
                    }
                }
            } else {
                redraw = false;
            }
            let ctl = lock_ctl(shared);
            // A look that was set since the commands were read must not wait.
            if !ctl.stop
                && ctl.seek.is_none()
                && ctl.window_cmd.is_none()
                && !ctl.playing
                && ctl.render_seq == applied_render_seq
            {
                drop(shared.cv.wait(ctl));
            }
            continue;
        }

        if has_video && !all_threads {
            all_threads = true;
            if let Err(e) = player.set_threads(oc_media::default_threads()) {
                shared.report_error(format!("PLAYBACK_INVALID: {e}"), thread_playing);
                continue;
            }
        }

        if has_video {
            if pending_video.is_none() {
                let restart = if trim_requested { trim_start } else { 0 };
                match fetch_trimmed_frame(&mut player, trim_start, trim_end, loop_video) {
                    Ok(TrimmedFetch::Frame(frame)) => pending_video = Some(frame),
                    Ok(TrimmedFetch::Wrapped(frame)) => {
                        let now = now_ns(base);
                        clock_start = now.saturating_sub(frame.pts_ns);
                        paused_at = now;
                        audio.flush(true);
                        pending_video = Some(frame);
                    }
                    Ok(TrimmedFetch::End) => {
                        match handle_end_of_stream(
                            shared,
                            &mut player,
                            &mut audio,
                            loop_video,
                            thread_playing,
                            now_ns(base),
                            &mut clock_start,
                            &mut paused_at,
                            &mut pending_video,
                            &mut needs_preview,
                            restart,
                        ) {
                            Ok(()) => {}
                            Err(e) => {
                                shared.report_error(format!("PLAYBACK_INVALID: {e}"), thread_playing);
                            }
                        }
                        continue;
                    }
                    Err(e) => {
                        shared.report_error(format!("PLAYBACK_INVALID: {e}"), thread_playing);
                        continue;
                    }
                }
            }
            let until_ns = {
                let frame = pending_video.as_ref().unwrap();
                let end = frame.pts_ns.saturating_add(frame.duration_ns.max(0));
                end.saturating_add(AUDIO_AHEAD_NS)
            };
            if has_audio && audio.has_output() {
                if let Err(e) = audio.pump(
                    &mut player,
                    until_ns,
                    false,
                    trim_start,
                    trim_end,
                    volume,
                ) {
                    shared.report_error(format!("PLAYBACK_INVALID: {e}"), thread_playing);
                    continue;
                }
            }
            {
                let ctl = lock_ctl(shared);
                if ctl.stop || ctl.seek.is_some() || ctl.window_cmd.is_some() || !ctl.playing {
                    continue;
                }
            }
            let pts_ns = pending_video.as_ref().unwrap().pts_ns;
            let due = clock_start.saturating_add(pts_ns);
            let mut wait_ns = due.saturating_sub(now_ns(base));
            if has_audio && audio.has_output() && wait_ns > AUDIO_REFILL.as_nanos() as i64 {
                // The stream runs dry before the picture is due, as in screen
                // recordings where nothing moves: come back here and refill it.
                let ctl = lock_ctl(shared);
                if !ctl.stop && ctl.seek.is_none() && ctl.window_cmd.is_none() && ctl.playing {
                    drop(shared.cv.wait_timeout(ctl, AUDIO_REFILL));
                }
                continue;
            }
            if wait_ns > 0 {
                let mut ctl = lock_ctl(shared);
                while wait_ns > 0 {
                    if ctl.stop || ctl.seek.is_some() || ctl.window_cmd.is_some() || !ctl.playing {
                        break;
                    }
                    let duration = Duration::from_nanos(wait_ns as u64);
                    let (guard, timeout) = shared
                        .cv
                        .wait_timeout(ctl, duration)
                        .unwrap_or_else(|e| e.into_inner());
                    ctl = guard;
                    if timeout.timed_out() {
                        break;
                    }
                    wait_ns = due.saturating_sub(now_ns(base));
                }
                if ctl.stop || ctl.seek.is_some() || ctl.window_cmd.is_some() || !ctl.playing {
                    continue;
                }
            } else if wait_ns < -LATE_DROP_NS {
                // Too far behind (slow software decode): re-sync instead of
                // staying late for every following frame.
                clock_start = now_ns(base).saturating_sub(pts_ns);
            }
            {
                let ctl = lock_ctl(shared);
                if ctl.stop || ctl.seek.is_some() || ctl.window_cmd.is_some() || !ctl.playing {
                    continue;
                }
            }
            let frame = pending_video.take().unwrap();
            shared.progress.store(frame.pts_ns, Ordering::Release);
            if let Some(win) = active_window.as_mut() {
                if let Some((dw, dh)) = present(win, &mut window_config, &frame, &render, &mut hdr_types) {
                    shared.display.store(pack_display(dw, dh), Ordering::Release);
                }
            }
            last_frame = Some(frame);
        } else if has_audio {
            match audio.pump(&mut player, i64::MAX / 2, true, trim_start, trim_end, volume) {
                Ok(true) => {
                    if audio.pending.is_some() {
                        // Audio buffer is full: wait for it to drain rather
                        // than spinning on core.
                        let ctl = lock_ctl(shared);
                        if !ctl.stop && ctl.seek.is_none() && ctl.window_cmd.is_none() && ctl.playing {
                            let _ = shared.cv.wait_timeout(ctl, Duration::from_millis(10));
                        }
                    }
                }
                Ok(false) => {
                    if loop_video && !audio.has_output() {
                        // No audio device to loop through: stop rather than
                        // spinning on an endless silent audio-only stream.
                        shared.report_ended();
                        audio.pause();
                        paused_at = now_ns(base);
                        thread_playing = false;
                    } else {
                        let restart = if trim_requested { trim_start } else { 0 };
                        match handle_end_of_stream(
                            shared,
                            &mut player,
                            &mut audio,
                            loop_video,
                            thread_playing,
                            now_ns(base),
                            &mut clock_start,
                            &mut paused_at,
                            &mut pending_video,
                            &mut needs_preview,
                            restart,
                        ) {
                            Ok(()) => {}
                            Err(e) => {
                                shared.report_error(
                                    format!("PLAYBACK_INVALID: {e}"),
                                    thread_playing,
                                );
                            }
                        }
                    }
                }
                Err(e) => {
                    shared.report_error(format!("PLAYBACK_INVALID: {e}"), thread_playing);
                }
            }
        } else {
            let restart = if trim_requested { trim_start } else { 0 };
            match handle_end_of_stream(
                shared,
                &mut player,
                &mut audio,
                loop_video,
                thread_playing,
                now_ns(base),
                &mut clock_start,
                &mut paused_at,
                &mut pending_video,
                &mut needs_preview,
                restart,
            ) {
                Ok(()) => {}
                Err(e) => {
                    shared.report_error(format!("PLAYBACK_INVALID: {e}"), thread_playing);
                }
            }
        }
    }
}

enum TrimmedFetch {
    Frame(VideoFrame),
    Wrapped(VideoFrame),
    End,
}

/// Fetch the next frame inside `[trim_start, trim_end)`.  Frames before the
/// trim start are skipped; when the range end is reached and `wrap` is set the
/// player seeks back to `trim_start` and returns the first frame in range as
/// [`TrimmedFetch::Wrapped`].
fn fetch_trimmed_frame(
    player: &mut Player,
    trim_start: i64,
    trim_end: i64,
    wrap: bool,
) -> Result<TrimmedFetch, String> {
    loop {
        let Some(frame) = player.next_video_frame().map_err(|e| e.to_string())? else {
            return Ok(TrimmedFetch::End);
        };
        if frame.pts_ns < trim_start {
            continue;
        }
        if frame.pts_ns >= trim_end {
            if !wrap {
                return Ok(TrimmedFetch::End);
            }
            player.seek(trim_start).map_err(|e| e.to_string())?;
            loop {
                let Some(first) = player.next_video_frame().map_err(|e| e.to_string())? else {
                    return Ok(TrimmedFetch::End);
                };
                if first.pts_ns < trim_start {
                    continue;
                }
                if first.pts_ns >= trim_end {
                    return Ok(TrimmedFetch::End);
                }
                return Ok(TrimmedFetch::Wrapped(first));
            }
        }
        return Ok(TrimmedFetch::Frame(frame));
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_end_of_stream(
    shared: &Shared,
    player: &mut Player,
    audio: &mut AudioPlayer,
    loop_video: bool,
    playing: bool,
    now: i64,
    clock_start: &mut i64,
    paused_at: &mut i64,
    pending_video: &mut Option<VideoFrame>,
    needs_preview: &mut bool,
    restart_pts_ns: i64,
) -> Result<(), String> {
    if loop_video {
        player.seek(restart_pts_ns).map_err(|e| e.to_string())?;
        *pending_video = None;
        *needs_preview = false;
        *clock_start = now.saturating_sub(restart_pts_ns);
        *paused_at = now;
        audio.flush(playing);
        Ok(())
    } else {
        shared.report_ended();
        *paused_at = now;
        audio.pause();
        Ok(())
    }
}
