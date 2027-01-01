//! Playback core for the JNI bridge: `oc-player` behind a handle plus
//! the packed wire formats Kotlin parses.
//!
//! All integers are big-endian unless stated otherwise (the PCM16 audio
//! payload is little-endian).  Formats:
//!
//! * **Info (78 bytes, version 1)**
//!   ```text
//!   offset 0      version (1)
//!   offset 1..9   duration_ns (i64)
//!   offset 9      has_video (0/1)
//!   offset 10..14 video width (u32, 0 when there is no video track)
//!   offset 14..18 video height (u32)
//!   offset 18..22 fps * 1000 (u32, rounded)
//!   offset 22     has_audio (0/1, or 2 for sound that cannot be decoded)
//!   offset 23..27 sample_rate (u32)
//!   offset 27..29 channels (u16)
//!   offset 29..45 video codec name, ASCII, zero-padded to 16 bytes
//!   offset 45..61 audio codec name, ASCII, zero-padded to 16 bytes
//!   offset 61..77 container name, ASCII, zero-padded to 16 bytes
//!   offset 77     whether the container says that the video is HDR (0/1)
//!   ```
//! * **Video frame (version 1, 36-byte header)**
//!   ```text
//!   offset 0      version (1)
//!   offset 1..9   pts_ns (i64)
//!   offset 9..17  duration_ns (i64)
//!   offset 17..21 width (u32, after any RGBA downscale)
//!   offset 21..25 height (u32, after any RGBA downscale)
//!   offset 25..29 original width (u32)
//!   offset 29..33 original height (u32)
//!   offset 33     bit_depth (u8)
//!   offset 34     chroma idc (0 mono, 1 = 4:2:0, 2 = 4:2:2,
//!                 3 = 4:4:0, 4 = 4:4:4)
//!   offset 35     format (u8): 0 = RGBA8,
//!   1 = NV12, 2 = P010.  For RGBA the payload is `width*height*4`
//!   bytes after the box downscale to `max_dim` on the longest edge
//!   (0 = no cap); the frame is already rotated upright per the
//!   container's display matrix, so the dimensions are the presentation
//!   dimensions.  NV12/P010 ignore `max_dim`, carry the full frame and
//!   stay in coded orientation.
//! * **Audio chunk (version 1, 19-byte header)**
//!   ```text
//!   offset 0      version (1)
//!   offset 1..9   pts_ns (i64)
//!   offset 9..13  frames per channel (u32)
//!   offset 13..17 sample_rate (u32)
//!   offset 17..19 channels (u16)
//!   offset 19..   frames * channels little-endian i16 PCM samples
//!   ```

use std::io::{Read, Seek, SeekFrom};
use std::sync::Mutex;

use oc_media::Chroma;
use oc_player::{AudioChunk, MediaInfo, Player, VideoFrame};

use crate::downscale_rgba;

/// Output pixel format for [`pack_video_frame`].
pub const FORMAT_RGBA: u8 = 0;
/// NV12 (8-bit 4:2:0 semi-planar).
pub const FORMAT_NV12: u8 = 1;
/// P010 (10-bit 4:2:0 semi-planar, 16-bit little-endian words).
pub const FORMAT_P010: u8 = 2;

pub const INFO_HEADER_SIZE: usize = 78;
/// 0 without sound, 1 with sound, 2 with sound that cannot be decoded.
const HAS_AUDIO: usize = 22;
/// The videos in motion photos take a few seconds.
const MAX_PART: i64 = 128 << 20;
pub const VIDEO_HEADER_SIZE: usize = 36;
pub const AUDIO_HEADER_SIZE: usize = 19;

/// An opened media file, shared between threads by the JNI layer.
///
/// Files open with one thread for video, which is all that a thumbnail, the
/// duration or a neighbouring page of the viewer needs. Each further thread
/// takes the memory of a picture; [`PlaybackHandle::use_all_threads`] starts
/// them when playback does.
pub struct PlaybackHandle {
    player: Mutex<Player>,
}

impl PlaybackHandle {
    /// Open media already in memory (MP4, Matroska/WebM or WAV bytes).
    pub fn open_bytes(data: Vec<u8>) -> Result<Self, String> {
        let player = Player::from_bytes_with_threads(data, 1).map_err(|e| e.to_string())?;
        Ok(PlaybackHandle {
            player: Mutex::new(player),
        })
    }

    /// Open media from a filesystem path.
    pub fn open_path(path: &str) -> Result<Self, String> {
        let player = Player::open_with_threads(path, 1).map_err(|e| e.to_string())?;
        Ok(PlaybackHandle {
            player: Mutex::new(player),
        })
    }

    /// Open media in a file, or in a part of it if `length` is above 0.
    pub fn open_file(mut file: std::fs::File, offset: i64, length: i64) -> Result<Self, String> {
        // Pipes and sockets cannot be read at any place.
        let size = file.metadata().ok().filter(|m| m.is_file()).ok_or("not a regular file")?.len();
        if length <= 0 {
            let player = Player::from_file(file, 1).map_err(|e| e.to_string())?;
            return Ok(PlaybackHandle { player: Mutex::new(player) });
        }
        let inside = offset >= 0 && offset.checked_add(length).is_some_and(|end| end as u64 <= size);
        if !inside || length > MAX_PART {
            return Err("the video is not inside of the file".to_string());
        }
        let mut data = vec![0; length as usize];
        file.seek(SeekFrom::Start(offset as u64))
            .and_then(|_| file.read_exact(&mut data))
            .map_err(|e| e.to_string())?;
        PlaybackHandle::open_bytes(data)
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Player>, String> {
        self.player
            .lock()
            .map_err(|_| "playback handle lock poisoned".to_string())
    }

    /// Take the underlying player for the native playback thread, which owns
    /// it exclusively for the rest of the session.
    pub fn into_player(self) -> Player {
        self.player
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Packed media info; see the module docs for the layout.
    pub fn info_packed(&self) -> Result<Vec<u8>, String> {
        let player = self.lock()?;
        let mut info = pack_info(player.info());
        if player.audio_problem().is_some() {
            info[HAS_AUDIO] = 2;
        }
        Ok(info)
    }

    /// Next video frame packed for Kotlin, `None` at end of stream.
    /// `format` is one of [`FORMAT_RGBA`] / [`FORMAT_NV12`] /
    /// [`FORMAT_P010`]; `max_dim` caps the longest edge for RGBA
    /// (`0` = no cap) and is ignored for the planar formats.
    pub fn next_video_packed(
        &self,
        format: u8,
        max_dim: u32,
    ) -> Result<Option<Vec<u8>>, String> {
        let mut player = self.lock()?;
        let frame = player
            .next_video_frame()
            .map_err(|e| e.to_string())?;
        Ok(frame.map(|f| pack_video_frame(&f, format, max_dim)))
    }

    /// Next audio chunk packed for Kotlin (PCM16 payload), `None` at
    /// end of stream.  Decodes at most `max_frames` frames per channel.
    pub fn next_audio_packed(&self, max_frames: usize) -> Result<Option<Vec<u8>>, String> {
        let mut player = self.lock()?;
        let chunk = player
            .next_audio(max_frames.max(1))
            .map_err(|e| e.to_string())?;
        Ok(chunk.map(|c| pack_audio_chunk(&c)))
    }

    /// Decodes video on as many threads as playback should use.
    pub fn use_all_threads(&self) -> Result<(), String> {
        self.lock()?
            .set_threads(oc_media::default_threads())
            .map_err(|e| e.to_string())
    }

    /// Seek to a presentation time in nanoseconds.
    pub fn seek(&self, pts_ns: i64) -> Result<(), String> {
        self.lock()?.seek(pts_ns).map_err(|e| e.to_string())
    }
}

fn fixed_name(out: &mut Vec<u8>, name: &str) {
    let bytes = name.as_bytes();
    let take = bytes.len().min(16);
    out.extend_from_slice(&bytes[..take]);
    out.resize(out.len() + (16 - take), 0);
}

/// Pack [`MediaInfo`] into the 78-byte info buffer documented above.
pub fn pack_info(info: &MediaInfo) -> Vec<u8> {
    let mut out = Vec::with_capacity(INFO_HEADER_SIZE);
    out.push(1u8);
    out.extend_from_slice(&info.duration_ns.to_be_bytes());
    match &info.video {
        Some(video) => {
            out.push(1);
            out.extend_from_slice(&video.width.to_be_bytes());
            out.extend_from_slice(&video.height.to_be_bytes());
            let fps_milli = (video.fps * 1000.0).round() as u32;
            out.extend_from_slice(&fps_milli.to_be_bytes());
        }
        None => {
            out.push(0);
            out.extend_from_slice(&0u32.to_be_bytes());
            out.extend_from_slice(&0u32.to_be_bytes());
            out.extend_from_slice(&0u32.to_be_bytes());
        }
    }
    match &info.audio {
        Some(audio) => {
            out.push(1);
            out.extend_from_slice(&audio.sample_rate.to_be_bytes());
            out.extend_from_slice(&audio.channels.to_be_bytes());
        }
        None => {
            out.push(0);
            out.extend_from_slice(&0u32.to_be_bytes());
            out.extend_from_slice(&0u16.to_be_bytes());
        }
    }
    fixed_name(
        &mut out,
        info.video.as_ref().map(|v| v.codec.as_str()).unwrap_or(""),
    );
    fixed_name(
        &mut out,
        info.audio.as_ref().map(|a| a.codec.as_str()).unwrap_or(""),
    );
    fixed_name(&mut out, &info.container);
    out.push(info.video.as_ref().is_some_and(|video| matches!(video.transfer, 16 | 18)) as u8);
    debug_assert_eq!(out.len(), INFO_HEADER_SIZE);
    out
}

fn chroma_idc(chroma: Chroma) -> u8 {
    match chroma {
        Chroma::Monochrome => 0,
        Chroma::Yuv420 => 1,
        Chroma::Yuv422 => 2,
        Chroma::Yuv440 => 3,
        Chroma::Yuv444 => 4,
    }
}

/// Pack one decoded video frame; see the module docs for the layout.
/// Unknown `format` values fall back to RGBA.  RGBA frames are rotated
/// upright (per the container's display matrix), so their dimensions are
/// the presentation dimensions; NV12/P010 stay in coded orientation.
pub fn pack_video_frame(frame: &VideoFrame, format: u8, max_dim: u32) -> Vec<u8> {
    let format = match format {
        FORMAT_NV12 => FORMAT_NV12,
        FORMAT_P010 => FORMAT_P010,
        _ => FORMAT_RGBA,
    };
    let coded_width = frame.width() as u32;
    let coded_height = frame.height() as u32;
    let (original_width, original_height, width, height, payload) = match format {
        FORMAT_NV12 => (
            coded_width,
            coded_height,
            coded_width,
            coded_height,
            frame.to_nv12(),
        ),
        FORMAT_P010 => (
            coded_width,
            coded_height,
            coded_width,
            coded_height,
            frame.to_p010(),
        ),
        _ => {
            let display_width = frame.display_width() as u32;
            let display_height = frame.display_height() as u32;
            let (width, height, rgba) = frame.to_rgba_near(max_dim as usize);
            let (width, height) = (width as u32, height as u32);
            let fits = max_dim == 0 || width.max(height) <= max_dim;
            let (width, height, payload) = if fits {
                (width, height, rgba)
            } else {
                downscale_rgba(width, height, rgba, max_dim)
            };
            (display_width, display_height, width, height, payload)
        }
    };
    let mut out = Vec::with_capacity(VIDEO_HEADER_SIZE + payload.len());
    out.push(1u8);
    out.extend_from_slice(&frame.pts_ns.to_be_bytes());
    out.extend_from_slice(&frame.duration_ns.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&original_width.to_be_bytes());
    out.extend_from_slice(&original_height.to_be_bytes());
    out.push(frame.bit_depth());
    out.push(chroma_idc(frame.chroma()));
    out.push(format);
    debug_assert_eq!(out.len(), VIDEO_HEADER_SIZE);
    out.extend_from_slice(&payload);
    out
}

/// Pack one audio chunk (PCM16 little-endian payload); see the module
/// docs for the layout.
pub fn pack_audio_chunk(chunk: &AudioChunk) -> Vec<u8> {
    let pcm = chunk.to_pcm16();
    let mut out = Vec::with_capacity(AUDIO_HEADER_SIZE + pcm.len());
    out.push(1u8);
    out.extend_from_slice(&chunk.pts_ns.to_be_bytes());
    out.extend_from_slice(&(chunk.frames() as u32).to_be_bytes());
    out.extend_from_slice(&chunk.sample_rate.to_be_bytes());
    out.extend_from_slice(&chunk.channels.to_be_bytes());
    debug_assert_eq!(out.len(), AUDIO_HEADER_SIZE);
    out.extend_from_slice(&pcm);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use oc_player::{AudioInfo, VideoInfo};

    fn be_u32(bytes: &[u8], offset: usize) -> u32 {
        u32::from_be_bytes(bytes[offset..offset + 4].try_into().unwrap())
    }

    #[test]
    fn pack_info_layout_with_audio_and_video() {
        let info = MediaInfo {
            container: "mp4".to_string(),
            duration_ns: 1_500_000_000,
            video: Some(VideoInfo {
                codec: "avc".to_string(),
                width: 96,
                height: 64,
                rotation: 0,
                fps: 10.0,
                transfer: 18,
            }),
            audio: Some(AudioInfo {
                codec: "aac".to_string(),
                sample_rate: 44100,
                channels: 2,
            }),
        };
        let packed = pack_info(&info);
        assert_eq!(packed.len(), INFO_HEADER_SIZE);
        assert_eq!(packed[0], 1);
        assert_eq!(
            i64::from_be_bytes(packed[1..9].try_into().unwrap()),
            1_500_000_000
        );
        assert_eq!(packed[9], 1);
        assert_eq!(be_u32(&packed, 10), 96);
        assert_eq!(be_u32(&packed, 14), 64);
        assert_eq!(be_u32(&packed, 18), 10_000);
        assert_eq!(packed[22], 1);
        assert_eq!(be_u32(&packed, 23), 44100);
        assert_eq!(u16::from_be_bytes(packed[27..29].try_into().unwrap()), 2);
        let name = |offset: usize| {
            let slice = &packed[offset..offset + 16];
            let end = slice.iter().position(|&b| b == 0).unwrap_or(16);
            std::str::from_utf8(&slice[..end]).unwrap().to_string()
        };
        assert_eq!(packed[77], 1);
        assert_eq!(name(29), "avc");
        assert_eq!(name(45), "aac");
        assert_eq!(name(61), "mp4");
    }

    #[test]
    fn pack_info_audio_only_zeroes_video_fields() {
        let info = MediaInfo {
            container: "wav".to_string(),
            duration_ns: 0,
            video: None,
            audio: Some(AudioInfo {
                codec: "pcm".to_string(),
                sample_rate: 48000,
                channels: 1,
            }),
        };
        let packed = pack_info(&info);
        assert_eq!(packed[9], 0);
        assert_eq!(be_u32(&packed, 10), 0);
        assert_eq!(packed[22], 1);
        assert_eq!(&packed[29..45], &[0u8; 16]);
    }

    #[test]
    fn pack_audio_chunk_header_and_pcm16_payload() {
        let chunk = AudioChunk {
            pts_ns: 5,
            sample_rate: 8000,
            channels: 2,
            samples: vec![0.0, 1.0, -1.0, 0.5],
        };
        let packed = pack_audio_chunk(&chunk);
        assert_eq!(packed.len(), AUDIO_HEADER_SIZE + 8);
        assert_eq!(packed[0], 1);
        assert_eq!(i64::from_be_bytes(packed[1..9].try_into().unwrap()), 5);
        assert_eq!(be_u32(&packed, 9), 2);
        assert_eq!(be_u32(&packed, 13), 8000);
        assert_eq!(u16::from_be_bytes(packed[17..19].try_into().unwrap()), 2);
        let sample = |i: usize| i16::from_le_bytes(packed[19 + i * 2..21 + i * 2].try_into().unwrap());
        assert_eq!(sample(0), 0);
        assert_eq!(sample(1), 32767);
        assert_eq!(sample(2), -32767);
        assert_eq!(sample(3), 16384);
    }

    #[test]
    fn pack_video_frame_rgba_downscales_and_carries_timing() {
        // 4x2 grey frame: black row then white row (BT.601 limited).
        let frame = VideoFrame {
            pts_ns: 42,
            duration_ns: 100,
            frame: oc_media::Frame {
                info: oc_media::FrameInfo {
                    width: 4,
                    height: 2,
                    bit_depth: 8,
                    chroma: Chroma::Yuv420,
                    color: Default::default(),
                },
                y: oc_media::Plane::new(vec![16u8, 16, 16, 16, 235, 235, 235, 235], 4, 2),
                u: Some(oc_media::Plane::new(vec![128u8, 128], 2, 1)),
                v: Some(oc_media::Plane::new(vec![128u8, 128], 2, 1)),
            },
            rotation: 0,
        };
        let packed = pack_video_frame(&frame, FORMAT_RGBA, 2);
        assert_eq!(packed.len(), VIDEO_HEADER_SIZE + 2 * 1 * 4);
        assert_eq!(i64::from_be_bytes(packed[1..9].try_into().unwrap()), 42);
        assert_eq!(i64::from_be_bytes(packed[9..17].try_into().unwrap()), 100);
        assert_eq!(be_u32(&packed, 17), 2);
        assert_eq!(be_u32(&packed, 21), 1);
        assert_eq!(be_u32(&packed, 25), 4);
        assert_eq!(be_u32(&packed, 29), 2);
        assert_eq!(packed[33], 8);
        assert_eq!(packed[34], 1);
        assert_eq!(packed[35], FORMAT_RGBA);
        // Box average of black+white rows is mid grey, opaque.
        assert_eq!(&packed[VIDEO_HEADER_SIZE..VIDEO_HEADER_SIZE + 4], &[128, 128, 128, 255]);
    }

    #[test]
    fn pack_video_frame_nv12_ignores_cap() {
        let frame = VideoFrame {
            pts_ns: 0,
            duration_ns: 0,
            frame: oc_media::Frame {
                info: oc_media::FrameInfo {
                    width: 2,
                    height: 2,
                    bit_depth: 8,
                    chroma: Chroma::Yuv420,
                    color: Default::default(),
                },
                y: oc_media::Plane::new(vec![16u8, 235, 16, 235], 2, 2),
                u: Some(oc_media::Plane::new(vec![128u8], 1, 1)),
                v: Some(oc_media::Plane::new(vec![128u8], 1, 1)),
            },
            rotation: 0,
        };
        let packed = pack_video_frame(&frame, FORMAT_NV12, 1);
        assert_eq!(packed[35], FORMAT_NV12);
        assert_eq!(be_u32(&packed, 17), 2);
        assert_eq!(packed.len(), VIDEO_HEADER_SIZE + 6);
    }

    #[test]
    fn pack_video_frame_rgba_applies_display_rotation() {
        // 4x2 frame: black top row (16), white bottom row (235).
        let frame = VideoFrame {
            pts_ns: 0,
            duration_ns: 0,
            frame: oc_media::Frame {
                info: oc_media::FrameInfo {
                    width: 4,
                    height: 2,
                    bit_depth: 8,
                    chroma: Chroma::Yuv420,
                    color: Default::default(),
                },
                y: oc_media::Plane::new(vec![16u8, 16, 16, 16, 235, 235, 235, 235], 4, 2),
                u: Some(oc_media::Plane::new(vec![128u8, 128], 2, 1)),
                v: Some(oc_media::Plane::new(vec![128u8, 128], 2, 1)),
            },
            rotation: 90,
        };
        let packed = pack_video_frame(&frame, FORMAT_RGBA, 0);
        // Rotated clockwise: 2x4; the original bottom row becomes the left
        // column, so every row is [white, black].
        assert_eq!(be_u32(&packed, 17), 2);
        assert_eq!(be_u32(&packed, 21), 4);
        assert_eq!(be_u32(&packed, 25), 2);
        assert_eq!(be_u32(&packed, 29), 4);
        let payload = &packed[VIDEO_HEADER_SIZE..];
        assert_eq!(payload.len(), 2 * 4 * 4);
        for row in payload.chunks(8) {
            assert_eq!(&row[..4], &[255, 255, 255, 255]);
            assert_eq!(&row[4..], &[0, 0, 0, 255]);
        }
    }
}
