//! Video editor core: render configuration, colour/geometry passes and the
//! export pipeline (lossless remux or pure-Rust HEVC re-encode).
//!
//! Everything here is host-testable (no Android dependency).  The JNI layer
//! in `jni.rs` and the native playback session in `native.rs` both use the
//! same [`RenderConfig`] layout, colour pass and geometry helpers so the
//! editor preview and the exported file match.
//!
//! Configuration layout (96 bytes, big-endian):
//!
//! ```text
//! [0]      version = 1
//! [1]      mute (u8)
//! [2]      edit quarter turns clockwise (u8, 0..3)
//! [3]      flip horizontal (u8)
//! [4..8]   aspect numerator (u32, 0 = original)
//! [8..12]  aspect denominator (u32)
//! [12..16] filter ordinal (u32, PhotoFilter order)
//! [16..20] filter intensity (f32)
//! [20..72] 13 adjustment values (f32 each, Adjustment order)
//! [72..76] preview max dimension (u32, 0 = default)
//! [76..80] reserved
//! [80..88] trim start (i64 ns)
//! [88..96] trim end (i64 ns, 0 = end of media)
//! ```

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use oc_hevc_enc::{Config as EncodeConfig, SequenceEncoder};
use oc_mp4::hvcc::{HvcC, SampleEntry};
use oc_mp4::mux_tracks::{identity_matrix, rotation_matrix, write_multi_track_mp4, MuxSample, MuxTrack};
use oc_mp4::{Movie, Track};
use oc_player::Player;

pub const CONFIG_LEN: usize = 96;
const ADJUSTMENT_COUNT: usize = 13;
const FILTER_COUNT: u32 = 10;

/// One run of the editor's colour and geometry state.
#[derive(Clone, Debug)]
pub struct RenderConfig {
    pub mute: bool,
    pub quarter_turns: u8,
    pub flip_h: bool,
    pub aspect_num: u32,
    pub aspect_den: u32,
    pub filter: u32,
    pub filter_intensity: f32,
    pub adjustments: [f32; ADJUSTMENT_COUNT],
    pub max_dim: u32,
    pub trim_start_ns: i64,
    pub trim_end_ns: i64,
}

impl Default for RenderConfig {
    fn default() -> RenderConfig {
        RenderConfig {
            mute: false,
            quarter_turns: 0,
            flip_h: false,
            aspect_num: 0,
            aspect_den: 0,
            filter: 0,
            filter_intensity: 1.0,
            adjustments: [0.0; ADJUSTMENT_COUNT],
            max_dim: 0,
            trim_start_ns: 0,
            trim_end_ns: 0,
        }
    }
}

fn be32(bytes: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn be64(bytes: &[u8], at: usize) -> i64 {
    let mut buf = [0u8; 8];
    buf.copy_from_slice(&bytes[at..at + 8]);
    i64::from_be_bytes(buf)
}

impl RenderConfig {
    pub fn parse(bytes: &[u8]) -> Result<RenderConfig, String> {
        if bytes.len() < CONFIG_LEN {
            return Err(format!("render config is {} bytes, expected {CONFIG_LEN}", bytes.len()));
        }
        if bytes[0] != 1 {
            return Err(format!("unsupported render config version {}", bytes[0]));
        }
        let mut adjustments = [0.0f32; ADJUSTMENT_COUNT];
        for (i, slot) in adjustments.iter_mut().enumerate() {
            let bits = be32(bytes, 20 + i * 4);
            *slot = f32::from_bits(bits);
        }
        let filter = be32(bytes, 12);
        let cfg = RenderConfig {
            mute: bytes[1] != 0,
            quarter_turns: bytes[2] % 4,
            flip_h: bytes[3] != 0,
            aspect_num: be32(bytes, 4),
            aspect_den: be32(bytes, 8),
            filter: if filter < FILTER_COUNT { filter } else { 0 },
            filter_intensity: f32::from_bits(be32(bytes, 16)),
            adjustments,
            max_dim: be32(bytes, 72),
            trim_start_ns: be64(bytes, 80).max(0),
            trim_end_ns: be64(bytes, 88).max(0),
        };
        Ok(cfg)
    }

    /// True when an adjustment or filter changes pixel colours.
    pub fn look_active(&self) -> bool {
        let filter_on = self.filter != 0 && self.filter_intensity.clamp(0.0, 1.0) > 0.0;
        filter_on || self.adjustments.iter().any(|v| v.abs() >= 0.005)
    }

    /// True when editor-applied geometry (turns, flip or aspect crop) is set.
    pub fn geometry_active(&self) -> bool {
        self.quarter_turns % 4 != 0 || self.flip_h || self.aspect_active()
    }

    fn aspect_active(&self) -> bool {
        self.aspect_num > 0 && self.aspect_den > 0
    }

    /// Trim range clamped to the media duration (start, end) in nanoseconds.
    pub fn trim_range(&self, duration_ns: i64) -> (i64, i64) {
        let duration = duration_ns.max(1);
        let start = self.trim_start_ns.clamp(0, duration - 1);
        let mut end = if self.trim_end_ns > 0 {
            self.trim_end_ns.min(duration)
        } else {
            duration
        };
        if end <= start {
            end = duration;
        }
        if end <= start {
            end = start + 1;
        }
        (start, end)
    }
}

fn clamp01(v: f32) -> f32 {
    if v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    }
}

fn round_i32(v: f32) -> i32 {
    (v + 0.5).floor() as i32
}

fn byte_from_unit(v: f32) -> u8 {
    let q = (v * 255.0 + 0.5).floor() as i32;
    q.clamp(0, 255) as u8
}

/// Colour pass over packed RGBA8, mirroring `EditEngine.colorPass` in Kotlin
/// (same order of operations and constants).  Alpha is preserved.
pub fn color_pass_rgba(rgba: &mut [u8], width: usize, height: usize, cfg: &RenderConfig) {
    if !cfg.look_active() || width == 0 || height == 0 {
        return;
    }
    let total = width * height;
    if rgba.len() < total * 4 {
        return;
    }
    let a = &cfg.adjustments;
    let exposure = a[0];
    let brilliance = a[1];
    let highlights = a[2];
    let shadows = a[3];
    let contrast = a[4];
    let brightness = a[5];
    let black_point = a[6];
    let saturation = a[7];
    let vibrance = a[8];
    let warmth = a[9];
    let tint = a[10];
    let sharpness = a[11];
    let vignette = a[12];

    let filter = cfg.filter;
    let filter_amount = if filter == 0 {
        0.0
    } else {
        cfg.filter_intensity.clamp(0.0, 1.0)
    };

    let exp_scale = 2.0f32.powf(exposure);
    let bright_delta = brightness * 0.22;
    let contrast_factor = 1.0 + contrast * 0.7;
    let warmth_r = 1.0 + warmth * 0.22;
    let warmth_b = 1.0 - warmth * 0.22;
    let tint_g = 1.0 - tint * 0.16;
    let tint_rb = 1.0 + tint * 0.05;
    let black_level = black_point * 0.22;
    let black_inv = if black_level > 0.0 {
        1.0 / (1.0 - black_level)
    } else {
        0.0
    };
    let black_lift = if black_level < 0.0 { -black_level } else { 0.0 };
    let sat_factor = 1.0 + saturation;
    let vig_amount = vignette * 0.65;

    let inv_w = 1.0 / width as f32;
    let inv_h = 1.0 / height as f32;

    for y in 0..height {
        let dy = (y as f32 + 0.5) * inv_h - 0.5;
        let dy2 = dy * dy;
        let row = y * width;
        for x in 0..width {
            let at = (row + x) * 4;
            let mut r = rgba[at] as f32 / 255.0;
            let mut g = rgba[at + 1] as f32 / 255.0;
            let mut b = rgba[at + 2] as f32 / 255.0;

            if exp_scale != 1.0 || bright_delta != 0.0 {
                r = clamp01(r * exp_scale + bright_delta);
                g = clamp01(g * exp_scale + bright_delta);
                b = clamp01(b * exp_scale + bright_delta);
            }
            if brilliance != 0.0 {
                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                let d = 1.0 - luma;
                let lift = brilliance * 0.16 * d * d;
                let cf = 1.0 + brilliance * 0.14;
                r = clamp01((r + lift - 0.5) * cf + 0.5);
                g = clamp01((g + lift - 0.5) * cf + 0.5);
                b = clamp01((b + lift - 0.5) * cf + 0.5);
            }
            if highlights != 0.0 {
                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                let f = 1.0 + highlights * 0.45 * luma * luma;
                r = clamp01(r * f);
                g = clamp01(g * f);
                b = clamp01(b * f);
            }
            if shadows != 0.0 {
                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                let d = 1.0 - luma;
                let add = shadows * 0.28 * d * d;
                r = clamp01(r + add);
                g = clamp01(g + add);
                b = clamp01(b + add);
            }
            if black_level > 0.0 {
                r = clamp01((r - black_level) * black_inv);
                g = clamp01((g - black_level) * black_inv);
                b = clamp01((b - black_level) * black_inv);
            } else if black_level < 0.0 {
                let keep = 1.0 - black_lift;
                r = clamp01(black_lift + r * keep);
                g = clamp01(black_lift + g * keep);
                b = clamp01(black_lift + b * keep);
            }
            if contrast != 0.0 {
                r = clamp01((r - 0.5) * contrast_factor + 0.5);
                g = clamp01((g - 0.5) * contrast_factor + 0.5);
                b = clamp01((b - 0.5) * contrast_factor + 0.5);
            }
            if saturation != 0.0 {
                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                r = clamp01(luma + (r - luma) * sat_factor);
                g = clamp01(luma + (g - luma) * sat_factor);
                b = clamp01(luma + (b - luma) * sat_factor);
            }
            if vibrance != 0.0 {
                let mx = r.max(g).max(b);
                let mn = r.min(g).min(b);
                let vf = 1.0 + vibrance * (1.0 - (mx - mn)) * 1.1;
                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                r = clamp01(luma + (r - luma) * vf);
                g = clamp01(luma + (g - luma) * vf);
                b = clamp01(luma + (b - luma) * vf);
            }
            if warmth != 0.0 {
                r = clamp01(r * warmth_r);
                b = clamp01(b * warmth_b);
            }
            if tint != 0.0 {
                g = clamp01(g * tint_g);
                r = clamp01(r * tint_rb);
                b = clamp01(b * tint_rb);
            }
            if filter_amount > 0.0 {
                let mut fr = r;
                let mut fg = g;
                let mut fb = b;
                match filter {
                    1 => {
                        // VIBRANT
                        let luma = 0.2126 * fr + 0.7152 * fg + 0.0722 * fb;
                        fr = clamp01(luma + (fr - luma) * 1.32);
                        fg = clamp01(luma + (fg - luma) * 1.32);
                        fb = clamp01(luma + (fb - luma) * 1.32);
                        fr = clamp01((fr - 0.5) * 1.08 + 0.51);
                        fg = clamp01((fg - 0.5) * 1.08 + 0.51);
                        fb = clamp01((fb - 0.5) * 1.08 + 0.51);
                    }
                    2 => {
                        // WARM
                        fr = clamp01(fr * 1.12 + 0.01);
                        fg = clamp01(fg * 1.02);
                        fb = clamp01(fb * 0.88);
                    }
                    3 => {
                        // COOL
                        fr = clamp01(fr * 0.90);
                        fg = clamp01(fg * 1.01);
                        fb = clamp01(fb * 1.12 + 0.01);
                    }
                    4 => {
                        // MONO
                        let gray = 0.2126 * fr + 0.7152 * fg + 0.0722 * fb;
                        let c = clamp01((gray - 0.5) * 1.12 + 0.5);
                        fr = c;
                        fg = c;
                        fb = c;
                    }
                    5 => {
                        // SILVERTONE
                        let gray = 0.2126 * fr + 0.7152 * fg + 0.0722 * fb;
                        let c = clamp01((gray - 0.5) * 1.10 + 0.52);
                        fr = clamp01(c * 1.08);
                        fg = c;
                        fb = clamp01(c * 0.86);
                    }
                    6 => {
                        // NOIR
                        let gray = 0.2126 * fr + 0.7152 * fg + 0.0722 * fb;
                        let c = clamp01((gray - 0.5) * 1.5 + 0.47);
                        fr = c;
                        fg = c;
                        fb = c;
                    }
                    7 => {
                        // DRAMATIC
                        let luma = 0.2126 * fr + 0.7152 * fg + 0.0722 * fb;
                        fr = clamp01(((luma + (fr - luma) * 0.72) - 0.5) * 1.36 + 0.5);
                        fg = clamp01(((luma + (fg - luma) * 0.72) - 0.5) * 1.36 + 0.5);
                        fb = clamp01(((luma + (fb - luma) * 0.72) - 0.5) * 1.36 + 0.5);
                    }
                    8 => {
                        // DRAMATIC_WARM
                        let luma = 0.2126 * fr + 0.7152 * fg + 0.0722 * fb;
                        fr = clamp01(((luma + (fr - luma) * 0.8) - 0.5) * 1.32 + 0.5);
                        fg = clamp01(((luma + (fg - luma) * 0.8) - 0.5) * 1.32 + 0.5);
                        fb = clamp01(((luma + (fb - luma) * 0.8) - 0.5) * 1.32 + 0.5);
                        fr = clamp01(fr * 1.10 + 0.01);
                        fb = clamp01(fb * 0.90);
                    }
                    9 => {
                        // DRAMATIC_COOL
                        let luma = 0.2126 * fr + 0.7152 * fg + 0.0722 * fb;
                        fr = clamp01(((luma + (fr - luma) * 0.8) - 0.5) * 1.32 + 0.5);
                        fg = clamp01(((luma + (fg - luma) * 0.8) - 0.5) * 1.32 + 0.5);
                        fb = clamp01(((luma + (fb - luma) * 0.8) - 0.5) * 1.32 + 0.5);
                        fr = clamp01(fr * 0.90);
                        fb = clamp01(fb * 1.10 + 0.01);
                    }
                    _ => {}
                }
                r = clamp01(r + (fr - r) * filter_amount);
                g = clamp01(g + (fg - g) * filter_amount);
                b = clamp01(b + (fb - b) * filter_amount);
            }
            if vignette != 0.0 {
                let dx = (x as f32 + 0.5) * inv_w - 0.5;
                let radial = (dx * dx + dy2) * 2.0;
                let vf = 1.0 - vig_amount * radial;
                r = clamp01(r * vf);
                g = clamp01(g * vf);
                b = clamp01(b * vf);
            }
            rgba[at] = byte_from_unit(r);
            rgba[at + 1] = byte_from_unit(g);
            rgba[at + 2] = byte_from_unit(b);
        }
    }

    if sharpness.abs() > 0.01 {
        sharpen_rgba(rgba, width, height, sharpness * 1.1);
    }
}

/// 3x3 box-blur unsharp mask / softening pass, matching `EditEngine.sharpen`.
fn sharpen_rgba(rgba: &mut [u8], width: usize, height: usize, amount: f32) {
    let src = rgba.to_vec();
    let positive = amount > 0.0;
    let soften = if positive { 0.0 } else { (-amount).clamp(0.0, 1.0) };
    for y in 0..height {
        let y0 = y.saturating_sub(1);
        let y1 = if y + 1 < height { y + 1 } else { height - 1 };
        for x in 0..width {
            let x0 = x.saturating_sub(1);
            let x1 = if x + 1 < width { x + 1 } else { width - 1 };
            let p = (y * width + x) * 4;
            let r = src[p] as i32;
            let g = src[p + 1] as i32;
            let b = src[p + 2] as i32;
            let mut sr = 0i32;
            let mut sg = 0i32;
            let mut sb = 0i32;
            for yy in y0..=y1 {
                for xx in x0..=x1 {
                    let q = (yy * width + xx) * 4;
                    sr += src[q] as i32;
                    sg += src[q + 1] as i32;
                    sb += src[q + 2] as i32;
                }
            }
            let count = ((x1 - x0 + 1) * (y1 - y0 + 1)) as f32;
            let br = sr as f32 / count;
            let bg = sg as f32 / count;
            let bb = sb as f32 / count;
            let (nr, ng, nb) = if positive {
                (
                    round_i32(r as f32 + amount * (r as f32 - br)),
                    round_i32(g as f32 + amount * (g as f32 - bg)),
                    round_i32(b as f32 + amount * (b as f32 - bb)),
                )
            } else {
                (
                    round_i32(r as f32 + soften * (br - r as f32)),
                    round_i32(g as f32 + soften * (bg - g as f32)),
                    round_i32(b as f32 + soften * (bb - b as f32)),
                )
            };
            rgba[p] = nr.clamp(0, 255) as u8;
            rgba[p + 1] = ng.clamp(0, 255) as u8;
            rgba[p + 2] = nb.clamp(0, 255) as u8;
        }
    }
}

/// Rotate packed RGBA clockwise by a multiple of 90 degrees (same mapping as
/// `oc-player`'s `rotate_rgba_cw`).
pub fn rotate_rgba_cw(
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

/// Mirror every row horizontally.
pub fn flip_rgba_horizontal(src: Vec<u8>, width: usize, height: usize) -> Vec<u8> {
    if src.len() < width * height * 4 {
        return src;
    }
    let mut out = vec![0u8; src.len()];
    let row_bytes = width * 4;
    for y in 0..height {
        let src_row = &src[y * row_bytes..(y + 1) * row_bytes];
        let dst_row = &mut out[y * row_bytes..(y + 1) * row_bytes];
        for x in 0..width {
            let sx = (width - 1 - x) * 4;
            dst_row[x * 4..x * 4 + 4].copy_from_slice(&src_row[sx..sx + 4]);
        }
    }
    out
}

/// Centre crop dimensions for an aspect ratio, matching `EditEngine.geometryPass`.
fn crop_dims(width: usize, height: usize, num: u32, den: u32) -> (usize, usize) {
    if num == 0 || den == 0 || width == 0 || height == 0 {
        return (width, height);
    }
    let aspect = num as f32 / den as f32;
    if width as f32 / height as f32 > aspect {
        let out_w = ((height as f32 * aspect + 0.5).floor() as i64).clamp(1, width as i64) as usize;
        (out_w, height)
    } else {
        let out_h = ((width as f32 / aspect + 0.5).floor() as i64).clamp(1, height as i64) as usize;
        (width, out_h)
    }
}

fn crop_rgba_center(src: &[u8], width: usize, height: usize, out_w: usize, out_h: usize) -> Vec<u8> {
    if out_w == width && out_h == height {
        return src.to_vec();
    }
    let x0 = (width - out_w) / 2;
    let y0 = (height - out_h) / 2;
    let mut out = vec![0u8; out_w * out_h * 4];
    for y in 0..out_h {
        let src_start = ((y0 + y) * width + x0) * 4;
        let dst_start = y * out_w * 4;
        out[dst_start..dst_start + out_w * 4]
            .copy_from_slice(&src[src_start..src_start + out_w * 4]);
    }
    out
}

/// Output dimensions after container rotation, edit turns, flip and aspect crop.
pub fn geometry_dims(
    width: usize,
    height: usize,
    container_rotation: u16,
    cfg: &RenderConfig,
) -> (usize, usize) {
    let (mut w, mut h) = if container_rotation % 180 == 90 {
        (height, width)
    } else {
        (width, height)
    };
    if cfg.quarter_turns % 2 == 1 {
        std::mem::swap(&mut w, &mut h);
    }
    if cfg.aspect_active() {
        crop_dims(w, h, cfg.aspect_num, cfg.aspect_den)
    } else {
        (w, h)
    }
}

/// Apply container rotation (clockwise), edit flip, edit quarter turns and
/// centre aspect crop, yielding an upright buffer.
pub fn apply_geometry_upright(
    src: Vec<u8>,
    width: usize,
    height: usize,
    container_rotation: u16,
    cfg: &RenderConfig,
) -> (usize, usize, Vec<u8>) {
    let (mut w, mut h, mut buf) = rotate_rgba_cw(src, width, height, container_rotation);
    if cfg.flip_h {
        buf = flip_rgba_horizontal(buf, w, h);
    }
    let turns = (cfg.quarter_turns % 4) * 90;
    if turns != 0 {
        let rotated = rotate_rgba_cw(buf, w, h, turns as u16);
        w = rotated.0;
        h = rotated.1;
        buf = rotated.2;
    }
    if cfg.aspect_active() {
        let (ow, oh) = crop_dims(w, h, cfg.aspect_num, cfg.aspect_den);
        if ow != w || oh != h {
            buf = crop_rgba_center(&buf, w, h, ow, oh);
            w = ow;
            h = oh;
        }
    }
    (w, h, buf)
}

/// Full export/preview pipeline in coded orientation? No: colour pass on the
/// unrotated buffer first, then upright geometry (container rotation + edit).
pub fn process_frame_upright(
    src: Vec<u8>,
    width: usize,
    height: usize,
    container_rotation: u16,
    cfg: &RenderConfig,
) -> (usize, usize, Vec<u8>) {
    let mut buf = src;
    color_pass_rgba(&mut buf, width, height, cfg);
    apply_geometry_upright(buf, width, height, container_rotation, cfg)
}

// ---------------------------------------------------------------------
// Export: scaling, colour conversion, encoder sizing

/// Pick encoder dimensions (multiples of 64, at most 9 units = 576 px per
/// side) that preserve the aspect ratio.  Aspect error is minimised; among
/// candidates within 0.004 of the best error the largest area that does not
/// exceed twice the source area (in 64 px units) wins, which avoids both
/// pointless upscaling and needlessly tiny encodes.
pub fn fit_encode_dims(width: usize, height: usize) -> (usize, usize) {
    if width == 0 || height == 0 {
        return (64, 64);
    }
    let target = width as f64 / height as f64;
    let source_area = (width as f64 / 64.0) * (height as f64 / 64.0);
    let mut best_err = f64::INFINITY;
    let mut candidates: Vec<(usize, usize, f64)> = Vec::new();
    for cw in 1..=9usize {
        for ch in 1..=9usize {
            let aspect = cw as f64 / ch as f64;
            let err = ((aspect / target) - 1.0).abs();
            if err < best_err {
                best_err = err;
            }
            candidates.push((cw, ch, err));
        }
    }
    let bucket: Vec<(usize, usize, f64)> = candidates
        .into_iter()
        .filter(|(_, _, err)| *err <= best_err + 0.004)
        .collect();
    let mut chosen: Option<(usize, usize)> = None;
    let mut chosen_area = 0usize;
    for &(cw, ch, _) in &bucket {
        let area = cw * ch;
        if area as f64 <= source_area * 2.0 && area > chosen_area {
            chosen = Some((cw, ch));
            chosen_area = area;
        }
    }
    if chosen.is_none() {
        for &(cw, ch, _) in &bucket {
            let area = cw * ch;
            if area > chosen_area {
                chosen = Some((cw, ch));
                chosen_area = area;
            }
        }
    }
    let (cw, ch) = chosen.unwrap_or((1, 1));
    (cw * 64, ch * 64)
}

/// Area-average scale of packed RGBA8 (same floor-partition scheme as
/// `downscale_rgba` in the JNI crate).
pub fn scale_rgba(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if sw == dw && sh == dh && src.len() >= sw * sh * 4 {
        return src.to_vec();
    }
    let mut out = vec![0u8; dw * dh * 4];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return out;
    }
    for dy in 0..dh {
        let y0 = (dy * sh / dh).min(sh - 1);
        let y1 = (((dy + 1) * sh / dh).max(y0 + 1)).min(sh);
        for dx in 0..dw {
            let x0 = (dx * sw / dw).min(sw - 1);
            let x1 = (((dx + 1) * sw / dw).max(x0 + 1)).min(sw);
            let mut acc = [0u64; 4];
            for y in y0..y1 {
                let row = y * sw * 4;
                for x in x0..x1 {
                    let at = row + x * 4;
                    for c in 0..4 {
                        acc[c] += src[at + c] as u64;
                    }
                }
            }
            let n = ((x1 - x0) * (y1 - y0)) as u64;
            let at = (dy * dw + dx) * 4;
            for c in 0..4 {
                out[at + c] = ((acc[c] + n / 2) / n) as u8;
            }
        }
    }
    out
}

/// Packed RGBA8 to planar YUV 4:2:0 (BT.601 limited range), chroma from the
/// 2x2 luma-aligned block average when both dimensions are even.
pub fn rgba_to_yuv420(rgba: &[u8], width: usize, height: usize) -> Vec<u8> {
    let cw = (width + 1) / 2;
    let ch = (height + 1) / 2;
    let mut out = vec![0u8; width * height + cw * ch * 2];
    let (y_plane, uv) = out.split_at_mut(width * height);
    let (u_plane, v_plane) = uv.split_at_mut(cw * ch);
    let sample = |x: usize, y: usize| -> (f32, f32, f32) {
        let at = (y * width + x) * 4;
        (rgba[at] as f32, rgba[at + 1] as f32, rgba[at + 2] as f32)
    };
    for y in 0..height {
        for x in 0..width {
            let (r, g, b) = sample(x, y);
            let yy = 16.0 + 0.257 * r + 0.504 * g + 0.098 * b;
            y_plane[y * width + x] = yy.round().clamp(16.0, 235.0) as u8;
        }
    }
    for cy in 0..ch {
        for cx in 0..cw {
            let x0 = cx * 2;
            let y0 = cy * 2;
            let x1 = (x0 + 1).min(width - 1);
            let y1 = (y0 + 1).min(height - 1);
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            for yy in [y0, y1] {
                for xx in [x0, x1] {
                    let (sr, sg, sb) = sample(xx, yy);
                    r += sr;
                    g += sg;
                    b += sb;
                }
            }
            r *= 0.25;
            g *= 0.25;
            b *= 0.25;
            let u = 128.0 - 0.148 * r - 0.291 * g + 0.439 * b;
            let v = 128.0 + 0.439 * r - 0.368 * g - 0.071 * b;
            u_plane[cy * cw + cx] = u.round().clamp(16.0, 240.0) as u8;
            v_plane[cy * cw + cx] = v.round().clamp(16.0, 240.0) as u8;
        }
    }
    out
}

// ---------------------------------------------------------------------
// MP4 sample-entry rebuilding and source sample loading

fn bx(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 8);
    out.extend_from_slice(&((payload.len() + 8) as u32).to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(payload);
    out
}

fn visual_sample_entry(fourcc: &[u8; 4], width: u16, height: u16, children: &[Vec<u8>], compressor: &str) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&[0u8; 6]);
    p.extend_from_slice(&1u16.to_be_bytes());
    p.extend_from_slice(&[0u8; 16]);
    p.extend_from_slice(&width.to_be_bytes());
    p.extend_from_slice(&height.to_be_bytes());
    p.extend_from_slice(&0x0048_0000u32.to_be_bytes());
    p.extend_from_slice(&0x0048_0000u32.to_be_bytes());
    p.extend_from_slice(&0u32.to_be_bytes());
    p.extend_from_slice(&1u16.to_be_bytes());
    let mut name = [0u8; 32];
    let bytes = compressor.as_bytes();
    let take = bytes.len().min(31);
    name[0] = take as u8;
    name[1..1 + take].copy_from_slice(&bytes[..take]);
    p.extend_from_slice(&name);
    p.extend_from_slice(&0x0018u16.to_be_bytes());
    p.extend_from_slice(&(-1i16).to_be_bytes());
    for child in children {
        p.extend_from_slice(child);
    }
    bx(fourcc, &p)
}

fn hvc1_entry_from_hvcc(hvcc: &HvcC, width: u16, height: u16) -> Vec<u8> {
    let child = bx(b"hvcC", &hvcc.to_bytes());
    visual_sample_entry(b"hvc1", width, height, &[child], "")
}

fn colr_box(colr: &oc_mp4::hvcc::Colr) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&colr.kind);
    p.extend_from_slice(&colr.primaries.to_be_bytes());
    p.extend_from_slice(&colr.transfer.to_be_bytes());
    p.extend_from_slice(&colr.matrix.to_be_bytes());
    if &colr.kind == b"nclx" {
        p.push(if colr.full_range { 0x80 } else { 0x00 });
        p.push(0);
    }
    bx(b"colr", &p)
}

fn build_video_sample_entry(entry: &SampleEntry, width: u16, height: u16) -> Option<Vec<u8>> {
    let mut children = Vec::new();
    match &entry.fourcc {
        b"hvc1" | b"hev1" => {
            let hvcc = entry.hvc_c.as_ref()?;
            children.push(bx(b"hvcC", &hvcc.to_bytes()));
        }
        b"avc1" | b"avc3" => {
            let avcc = entry.avc_c.as_ref()?;
            children.push(bx(b"avcC", avcc));
        }
        _ => return None,
    }
    if let Some(colr) = &entry.colr {
        children.push(colr_box(colr));
    }
    if let Some((hs, vs)) = entry.pasp {
        let mut p = Vec::new();
        p.extend_from_slice(&hs.to_be_bytes());
        p.extend_from_slice(&vs.to_be_bytes());
        children.push(bx(b"pasp", &p));
    }
    if let Some((a, b, c)) = entry.btrt {
        let mut p = Vec::new();
        p.extend_from_slice(&a.to_be_bytes());
        p.extend_from_slice(&b.to_be_bytes());
        p.extend_from_slice(&c.to_be_bytes());
        children.push(bx(b"btrt", &p));
    }
    Some(visual_sample_entry(&entry.fourcc, width, height, &children, &entry.compressor))
}

fn build_audio_sample_entry(entry: &SampleEntry) -> Option<Vec<u8>> {
    if entry.fourcc != *b"mp4a" {
        return None;
    }
    let esds = entry.esds.as_ref()?;
    let channels = entry.channels.unwrap_or(0);
    let bits = entry.bits_per_sample.unwrap_or(16);
    let rate = entry.sample_rate.unwrap_or(0);
    let mut p = Vec::new();
    p.extend_from_slice(&[0u8; 6]);
    p.extend_from_slice(&1u16.to_be_bytes());
    p.extend_from_slice(&0u32.to_be_bytes());
    p.extend_from_slice(&0u32.to_be_bytes());
    p.extend_from_slice(&channels.to_be_bytes());
    p.extend_from_slice(&bits.to_be_bytes());
    p.extend_from_slice(&0u16.to_be_bytes());
    p.extend_from_slice(&0u16.to_be_bytes());
    p.extend_from_slice(&rate.to_be_bytes());
    p.extend_from_slice(&bx(b"esds", esds));
    if let Some((a, b, c)) = entry.btrt {
        let mut btrt = Vec::new();
        btrt.extend_from_slice(&a.to_be_bytes());
        btrt.extend_from_slice(&b.to_be_bytes());
        btrt.extend_from_slice(&c.to_be_bytes());
        p.extend_from_slice(&bx(b"btrt", &btrt));
    }
    Some(bx(b"mp4a", &p))
}

fn expand_stts(stts: &[(u32, u32)], count: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(count);
    for &(run, delta) in stts {
        for _ in 0..run {
            if out.len() >= count {
                break;
            }
            out.push(delta);
        }
        if out.len() >= count {
            break;
        }
    }
    out.resize(count, 0);
    out
}

fn expand_ctts(ctts: &[(u32, i32)], count: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(count);
    for &(run, offset) in ctts {
        for _ in 0..run {
            if out.len() >= count {
                break;
            }
            out.push(offset);
        }
        if out.len() >= count {
            break;
        }
    }
    out.resize(count, 0);
    out
}

struct SourceSample {
    data: Vec<u8>,
    duration: u32,
    offset: i32,
    sync: bool,
    decode_start: u64,
    pts: i64,
}

fn load_track_samples(path: &str, track: &Track) -> Result<Vec<SourceSample>, String> {
    let count = track.stsz.len();
    if count == 0 {
        return Ok(Vec::new());
    }
    let table = track.sample_table();
    if table.len() != count {
        return Err("sample table does not match sample count".to_string());
    }
    let durations = expand_stts(&track.stts, count);
    let offsets = expand_ctts(&track.ctts, count);
    let mut file = File::open(path).map_err(|e| format!("open source: {e}"))?;
    let mut out = Vec::with_capacity(count);
    let mut decode_start = 0u64;
    for i in 0..count {
        let (at, size) = table[i];
        file.seek(SeekFrom::Start(at)).map_err(|e| format!("seek source: {e}"))?;
        let mut data = vec![0u8; size as usize];
        file.read_exact(&mut data).map_err(|e| format!("read source sample: {e}"))?;
        let offset = offsets[i];
        let pts = decode_start as i64 + offset as i64;
        out.push(SourceSample {
            data,
            duration: durations[i],
            offset,
            sync: track.is_sync(i as u32),
            decode_start,
            pts,
        });
        decode_start += durations[i] as u64;
    }
    Ok(out)
}

fn source_duration_ns(src: &str, movie: &Movie) -> i64 {
    if let Ok(player) = Player::open_with_threads(src, 1) {
        let info = player.info();
        if info.duration_ns > 0 {
            return info.duration_ns;
        }
    }
    let mut duration = 0i64;
    if movie.timescale > 0 && movie.duration > 0 {
        duration = (movie.duration as f64 * 1e9 / movie.timescale as f64) as i64;
    }
    for track in &movie.tracks {
        if track.timescale == 0 {
            continue;
        }
        let ticks = track.first_pts() + track.presented_duration();
        duration = duration.max((ticks as f64 * 1e9 / track.timescale as f64) as i64);
    }
    duration
}

fn ticks_to_ns(ticks: f64, timescale: u32) -> f64 {
    ticks * 1e9 / timescale.max(1) as f64
}

fn ns_to_ticks(ns: f64, timescale: u32) -> f64 {
    ns * timescale.max(1) as f64 / 1e9
}

// ---------------------------------------------------------------------
// Lossless remux

/// Build the audio `MuxTrack` for `[start_ns, end_ns)`; `untrimmed` keeps the
/// original timing (including ctts offsets) instead of rebasing to zero.
fn build_audio_track(
    src: &str,
    movie: &Movie,
    start_ns: i64,
    end_ns: i64,
    untrimmed: bool,
) -> Option<MuxTrack> {
    let track = movie.audio_track()?;
    if track.timescale == 0 {
        return None;
    }
    let entry = track.sample_entry.as_ref()?;
    let entry_bytes = build_audio_sample_entry(entry)?;
    let samples = load_track_samples(src, track).ok()?;
    if samples.is_empty() {
        return None;
    }
    let mut selected: Vec<MuxSample> = Vec::new();
    if untrimmed {
        for s in &samples {
            selected.push(MuxSample {
                duration: s.duration.max(1),
                composition_offset: s.offset,
                sync: true,
                data: s.data.clone(),
            });
        }
    } else {
        let mut kept: Vec<&SourceSample> = Vec::new();
        for s in &samples {
            let pts_ns = ticks_to_ns(s.pts as f64, track.timescale);
            if pts_ns >= start_ns as f64 && pts_ns < end_ns as f64 {
                kept.push(s);
            }
        }
        if kept.is_empty() {
            return None;
        }
        let mut cum = 0i64;
        let mut raw_offsets = Vec::with_capacity(kept.len());
        for s in &kept {
            raw_offsets.push(cum + s.offset as i64);
            cum += s.duration.max(1) as i64;
        }
        let pmin = raw_offsets.iter().copied().min().unwrap_or(0);
        for (s, raw) in kept.iter().zip(raw_offsets) {
            selected.push(MuxSample {
                duration: s.duration.max(1),
                composition_offset: (raw - pmin).clamp(i32::MIN as i64, i32::MAX as i64) as i32,
                sync: true,
                data: s.data.clone(),
            });
        }
    }
    let _ = ns_to_ticks;
    Some(MuxTrack {
        handler: *b"soun",
        timescale: track.timescale,
        sample_entry: entry_bytes,
        width: 0,
        height: 0,
        volume: 0x0100,
        matrix: identity_matrix(),
        samples: selected,
    })
}

fn try_remux(
    src: &str,
    out: &str,
    cfg: &RenderConfig,
    progress: &dyn Fn(u32),
    cancelled: &dyn Fn() -> bool,
) -> Result<(), String> {
    let movie = oc_mp4::open(src).map_err(|e| format!("not an MP4 source: {e}"))?;
    let video = movie.video_track().ok_or_else(|| "no video track".to_string())?;
    if &video.handler != b"vide" || video.timescale == 0 {
        return Err("no video track".to_string());
    }
    let entry = video.sample_entry.as_ref().ok_or_else(|| "missing sample entry".to_string())?;
    if !matches!(&entry.fourcc, b"hvc1" | b"hev1" | b"avc1" | b"avc3") {
        return Err(format!("video codec {} cannot be remuxed", entry.codec_name()));
    }
    let v_entry = build_video_sample_entry(entry, video.width as u16, video.height as u16)
        .ok_or_else(|| "incomplete video sample entry".to_string())?;
    let duration_ns = source_duration_ns(src, &movie);
    if duration_ns <= 0 {
        return Err("unknown media duration".to_string());
    }
    let (trim_start_ns, trim_end_ns) = cfg.trim_range(duration_ns);
    let untrimmed = trim_start_ns <= 0 && trim_end_ns >= duration_ns;
    let v_samples = load_track_samples(src, video)?;
    if v_samples.is_empty() {
        return Err("video track has no samples".to_string());
    }
    if cancelled() {
        return Err("Export cancelled".to_string());
    }
    progress(120);

    let frame_dur_ns = v_samples
        .iter()
        .find(|s| s.duration > 0)
        .map(|s| ticks_to_ns(s.duration as f64, video.timescale))
        .unwrap_or(40_000_000.0);
    let tolerance_ns = (frame_dur_ns * 0.5).max(2_000_000.0);

    let mut eff_start_ns = 0i64;
    let mut eff_end_ns = trim_end_ns;
    let mut selected_range = 0usize..v_samples.len();
    let mut rebase = false;
    if !untrimmed {
        // Cut points must land on sync samples so the remuxed stream decodes
        // from its first sample; otherwise fall back to re-encoding.
        let syncs: Vec<(usize, f64)> = v_samples
            .iter()
            .enumerate()
            .filter(|(_, s)| s.sync)
            .map(|(i, s)| (i, ticks_to_ns(s.pts as f64, video.timescale)))
            .collect();
        if syncs.is_empty() {
            return Err("no random access points".to_string());
        }
        let start_idx;
        if trim_start_ns <= 0 {
            start_idx = 0;
            eff_start_ns = 0;
        } else {
            let best = syncs
                .iter()
                .min_by(|a, b| {
                    (a.1 - trim_start_ns as f64)
                        .abs()
                        .partial_cmp(&(b.1 - trim_start_ns as f64).abs())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .copied()
                .unwrap();
            if (best.1 - trim_start_ns as f64).abs() > tolerance_ns {
                return Err("trim start is not aligned to a sync sample".to_string());
            }
            start_idx = best.0;
            eff_start_ns = best.1.max(0.0).round() as i64;
        }
        let end_idx;
        if trim_end_ns >= duration_ns || (duration_ns - trim_end_ns).abs() <= tolerance_ns as i64 {
            end_idx = v_samples.len();
            eff_end_ns = duration_ns;
        } else {
            let best_end = syncs
                .iter()
                .filter(|(i, _)| *i > start_idx)
                .min_by(|a, b| {
                    (a.1 - trim_end_ns as f64)
                        .abs()
                        .partial_cmp(&(b.1 - trim_end_ns as f64).abs())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .copied();
            let Some((idx, pts_ns)) = best_end else {
                return Err("trim end is not aligned to a sync sample".to_string());
            };
            if (pts_ns - trim_end_ns as f64).abs() > tolerance_ns {
                return Err("trim end is not aligned to a sync sample".to_string());
            }
            end_idx = idx;
            eff_end_ns = pts_ns.round() as i64;
        }
        if end_idx <= start_idx {
            return Err("empty trim range".to_string());
        }
        selected_range = start_idx..end_idx;
        rebase = true;
    }
    if cancelled() {
        return Err("Export cancelled".to_string());
    }

    let mut video_samples = Vec::with_capacity(selected_range.len());
    if !rebase {
        for s in &v_samples[selected_range.clone()] {
            video_samples.push(MuxSample {
                duration: s.duration.max(1),
                composition_offset: s.offset,
                sync: s.sync,
                data: s.data.clone(),
            });
        }
    } else {
        let d_start = v_samples[selected_range.start].decode_start as i64;
        let mut raw: Vec<(i64, &SourceSample)> = Vec::with_capacity(selected_range.len());
        for s in &v_samples[selected_range.clone()] {
            let rel = s.decode_start as i64 - d_start + s.offset as i64;
            raw.push((rel, s));
        }
        let pmin = raw.iter().map(|(r, _)| *r).min().unwrap_or(0);
        let mut out_dur_total: i64 = 0;
        for (rel, s) in &raw {
            let dur = (*s).duration.max(1);
            out_dur_total += dur as i64;
            video_samples.push(MuxSample {
                duration: dur,
                composition_offset: (*rel - pmin).clamp(i32::MIN as i64, i32::MAX as i64) as i32,
                sync: (*s).sync,
                data: (*s).data.clone(),
            });
        }
        let _ = out_dur_total;
    }
    progress(450);
    if cancelled() {
        return Err("Export cancelled".to_string());
    }

    let mut tracks = vec![MuxTrack {
        handler: *b"vide",
        timescale: video.timescale,
        sample_entry: v_entry,
        width: video.width.min(u16::MAX as u32) as u16,
        height: video.height.min(u16::MAX as u32) as u16,
        volume: 0,
        matrix: rotation_matrix(video.rotation),
        samples: video_samples,
    }];
    if !cfg.mute {
        if let Some(audio_track) = build_audio_track(src, &movie, eff_start_ns, eff_end_ns, untrimmed) {
            tracks.push(audio_track);
        }
    }
    let bytes = write_multi_track_mp4(&tracks).ok_or_else(|| "MP4 muxer rejected the export".to_string())?;
    if cancelled() {
        return Err("Export cancelled".to_string());
    }
    std::fs::write(out, &bytes).map_err(|e| format!("write export: {e}"))?;
    progress(950);
    Ok(())
}

// ---------------------------------------------------------------------
// Re-encode export (HEVC via oc-hevc-enc, copied AAC audio)

fn build_hevc_samples(
    annexb: &[u8],
    width: u32,
    height: u32,
) -> Result<(HvcC, Vec<(Vec<u8>, bool)>, Vec<i32>), String> {
    let nals = oc_hevc::nal::split_annex_b(annexb);
    let pick = |ty: u8| -> Result<Vec<u8>, String> {
        nals.iter()
            .find(|n| !n.is_empty() && ((n[0] >> 1) & 0x3f) == ty)
            .map(|n| n.to_vec())
            .ok_or_else(|| format!("encoder output is missing NAL type {ty}"))
    };
    let (vps, sps_nal, pps_nal) = (pick(32)?, pick(33)?, pick(34)?);
    let sps = oc_hevc::param::Sps::parse_nal(&sps_nal).map_err(|e| format!("SPS: {e}"))?;
    let ptl = &sps.profile_tier_level;
    let mut constraint = 0u64;
    for b in ptl.constraint_flags {
        constraint = (constraint << 8) | b as u64;
    }
    let mut hvcc = HvcC::default();
    hvcc.configuration_version = 1;
    hvcc.general_profile_space = ptl.profile_space;
    hvcc.general_tier_flag = ptl.tier_flag as u8;
    hvcc.general_profile_idc = ptl.profile_idc;
    hvcc.general_profile_compatibility_flags = ptl.compatibility_flags;
    hvcc.general_constraint_indicator_flags = constraint << 16;
    hvcc.general_level_idc = ptl.level_idc;
    hvcc.min_spatial_segmentation_idc = 0;
    hvcc.parallelism_type = 0;
    hvcc.chroma_format = sps.chroma_format_idc as u8;
    hvcc.bit_depth_luma_minus8 = sps.bit_depth_luma.saturating_sub(8) as u8;
    hvcc.bit_depth_chroma_minus8 = sps.bit_depth_chroma.saturating_sub(8) as u8;
    hvcc.constant_frame_rate = 1;
    hvcc.num_temporal_layers = 1;
    hvcc.temporal_id_nested = 1;
    hvcc.length_size_minus_one = 3;
    hvcc.arrays = vec![
        (32, true, vec![vps]),
        (33, true, vec![sps_nal]),
        (34, true, vec![pps_nal.clone()]),
    ];
    let pps = oc_hevc::param::Pps::parse_nal(&pps_nal).map_err(|e| format!("PPS: {e}"))?;
    let pic_ctbs = (((width + 63) / 64) * ((height + 63) / 64)) as u32;
    let mut prev_poc: i32 = 0;
    let mut samples = Vec::new();
    let mut pocs = Vec::new();
    for nal in &nals {
        if nal.is_empty() {
            continue;
        }
        let ty = (nal[0] >> 1) & 0x3f;
        if matches!(ty, 19 | 1) {
            let mut data = Vec::with_capacity(nal.len() + 4);
            data.extend_from_slice(&(nal.len() as u32).to_be_bytes());
            data.extend_from_slice(nal);
            let hdr = oc_hevc::slice_header::SliceHeader::parse(nal, &sps, &pps, pic_ctbs)
                .map_err(|e| format!("slice header: {e}"))?;
            let lsb = hdr.poc_lsb as i32;
            let mut poc = (prev_poc & !0xF) | lsb;
            if poc < prev_poc - 8 {
                poc += 16;
            } else if poc > prev_poc + 8 {
                poc -= 16;
            }
            prev_poc = poc;
            samples.push((data, ty == 19));
            pocs.push(poc);
        }
    }
    Ok((hvcc, samples, pocs))
}

fn reencode_export(
    src: &str,
    out: &str,
    cfg: &RenderConfig,
    progress: &dyn Fn(u32),
    cancelled: &dyn Fn() -> bool,
) -> Result<(), String> {
    progress(10);
    if cancelled() {
        return Err("Export cancelled".to_string());
    }
    let mut player = Player::open_with_threads(src, 1).map_err(|e| format!("open source: {e}"))?;
    let info = player.info().clone();
    let video_info = info.video.clone().ok_or_else(|| "source has no video track".to_string())?;
    let duration_ns = info.duration_ns.max(1);
    let (trim_start, trim_end) = cfg.trim_range(duration_ns);
    if trim_end <= trim_start {
        return Err("trim range is empty".to_string());
    }
    if trim_start > 0 {
        player.seek(trim_start).map_err(|e| format!("seek source: {e}"))?;
    }

    let mut encoder: Option<SequenceEncoder> = None;
    let mut enc_w = 0usize;
    let mut enc_h = 0usize;
    let mut annexb: Vec<u8> = Vec::new();
    let mut count = 0usize;
    let mut first_pts_ns = 0i64;
    let mut last_pts_ns = 0i64;
    let span = (trim_end - trim_start).max(1) as f64;
    loop {
        if cancelled() {
            return Err("Export cancelled".to_string());
        }
        let frame = match player.next_video_frame().map_err(|e| format!("decode: {e}"))? {
            Some(frame) => frame,
            None => break,
        };
        if frame.pts_ns < trim_start {
            continue;
        }
        if frame.pts_ns >= trim_end {
            break;
        }
        let (fw, fh) = (frame.width(), frame.height());
        if fw == 0 || fh == 0 {
            continue;
        }
        let mut rgba = frame.to_rgba_near_unrotated(0).2;
        if cfg.look_active() {
            color_pass_rgba(&mut rgba, fw, fh, cfg);
        }
        let (uw, uh, upright) = apply_geometry_upright(rgba, fw, fh, frame.rotation, cfg);
        if encoder.is_none() {
            let dims = fit_encode_dims(uw, uh);
            enc_w = dims.0;
            enc_h = dims.1;
            encoder = Some(SequenceEncoder::new(EncodeConfig {
                width: enc_w as u32,
                height: enc_h as u32,
                qp: 28,
                weighted: true,
            }));
        }
        let scaled = scale_rgba(&upright, uw, uh, enc_w, enc_h);
        let yuv = rgba_to_yuv420(&scaled, enc_w, enc_h);
        let bytes = encoder
            .as_mut()
            .unwrap()
            .encode_frame(&yuv)
            .map_err(|e| format!("encode: {e}"))?;
        annexb.extend_from_slice(&bytes);
        if count == 0 {
            first_pts_ns = frame.pts_ns;
        }
        last_pts_ns = frame.pts_ns;
        count += 1;
        let frac = ((frame.pts_ns - trim_start) as f64 / span).clamp(0.0, 1.0);
        progress(10 + (frac * 800.0) as u32);
    }
    if count == 0 {
        return Err("no video frames in the trim range".to_string());
    }
    let _ = last_pts_ns;
    let tail = encoder
        .as_mut()
        .unwrap()
        .finish()
        .map_err(|e| format!("encode flush: {e}"))?;
    annexb.extend_from_slice(&tail);
    progress(840);
    if cancelled() {
        return Err("Export cancelled".to_string());
    }

    let (hvcc, samples, pocs) = build_hevc_samples(&annexb, enc_w as u32, enc_h as u32)?;
    if samples.len() != count {
        return Err(format!("encoder produced {} samples for {} frames", samples.len(), count));
    }
    let out_span = (trim_end - first_pts_ns).max(1) as f64;
    let mut fps = count as f64 * 1e9 / out_span;
    if !fps.is_finite() || fps < 1.0 {
        fps = 30.0;
    }
    if fps > 240.0 {
        fps = 240.0;
    }
    let timescale: u32 = 90_000;
    let frame_ticks = ((timescale as f64) / fps).round().max(1.0) as i32;
    let offsets: Vec<i32> = pocs
        .iter()
        .enumerate()
        .map(|(i, &poc)| (poc - i as i32).saturating_mul(frame_ticks))
        .collect();
    let entry = hvc1_entry_from_hvcc(&hvcc, enc_w as u16, enc_h as u16);
    let video_track = MuxTrack {
        handler: *b"vide",
        timescale,
        sample_entry: entry,
        width: enc_w as u16,
        height: enc_h as u16,
        volume: 0,
        matrix: identity_matrix(),
        samples: samples
            .into_iter()
            .enumerate()
            .map(|(i, (data, sync))| MuxSample {
                duration: frame_ticks as u32,
                composition_offset: offsets[i],
                sync,
                data,
            })
            .collect(),
    };
    progress(900);
    if cancelled() {
        return Err("Export cancelled".to_string());
    }

    let mut tracks = vec![video_track];
    if !cfg.mute && info.audio.is_some() {
        if let Ok(movie) = oc_mp4::open(src) {
            let untrimmed = trim_start <= 0 && trim_end >= duration_ns;
            if let Some(audio_track) = build_audio_track(src, &movie, trim_start, trim_end, untrimmed) {
                tracks.push(audio_track);
            }
        }
    }
    progress(940);
    let bytes = write_multi_track_mp4(&tracks).ok_or_else(|| "MP4 muxer rejected the export".to_string())?;
    if cancelled() {
        return Err("Export cancelled".to_string());
    }
    std::fs::write(out, &bytes).map_err(|e| format!("write export: {e}"))?;
    let _ = video_info;
    progress(1000);
    Ok(())
}

/// Export `src` to `out` applying `cfg`: lossless remux for trim/mute on
/// supported MP4 sources, otherwise a pure-Rust HEVC re-encode (video) with
/// copied AAC audio.  `progress` receives 0..=1000.
pub fn export_video(
    src: &str,
    out: &str,
    cfg: &RenderConfig,
    progress: &dyn Fn(u32),
    cancelled: &dyn Fn() -> bool,
) -> Result<(), String> {
    progress(0);
    if !cfg.look_active() && !cfg.geometry_active() {
        match try_remux(src, out, cfg, progress, cancelled) {
            Ok(()) => {
                progress(1000);
                return Ok(());
            }
            Err(_) => {
                // Fall through to re-encode (unsupported codec, unaligned trim
                // points, non-MP4 container, ...).
                if cancelled() {
                    return Err("Export cancelled".to_string());
                }
            }
        }
    }
    let result = reencode_export(src, out, cfg, progress, cancelled);
    if result.is_ok() {
        progress(1000);
    }
    result
}

// ---------------------------------------------------------------------
// Background export job (used by the JNI VideoExportNative wrapper)

struct JobState {
    /// 0..999 while running, 1000 done, -1 failed/cancelled.
    progress: AtomicI32,
    error: Mutex<Option<String>>,
    cancel: AtomicBool,
}

/// A background video export.  `src`/`out` are filesystem paths.
pub struct ExportState {
    state: Arc<JobState>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl ExportState {
    pub fn start(src: String, out: String, cfg: RenderConfig) -> ExportState {
        let state = Arc::new(JobState {
            progress: AtomicI32::new(0),
            error: Mutex::new(None),
            cancel: AtomicBool::new(false),
        });
        let thread_state = Arc::clone(&state);
        let handle = thread::Builder::new()
            .name("oc-video-export".to_string())
            .spawn(move || {
                let progress = |v: u32| {
                    if thread_state.cancel.load(Ordering::Acquire) {
                        return;
                    }
                    let clamped = v.min(999) as i32;
                    // Keep 1000 strictly for success (set after Run returns).
                    thread_state.progress.store(clamped, Ordering::Release);
                };
                let cancelled = || thread_state.cancel.load(Ordering::Acquire);
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    export_video(&src, &out, &cfg, &progress, &cancelled)
                }));
                let outcome = match result {
                    Ok(r) => r,
                    Err(_) => Err("export thread panicked".to_string()),
                };
                match outcome {
                    Ok(()) => {
                        thread_state.progress.store(1000, Ordering::Release);
                    }
                    Err(message) => {
                        *thread_state.error.lock().unwrap_or_else(|e| e.into_inner()) = Some(message);
                        thread_state.progress.store(-1, Ordering::Release);
                    }
                }
            })
            .ok();
        ExportState {
            state,
            thread: Mutex::new(handle),
        }
    }

    pub fn progress(&self) -> i32 {
        self.state.progress.load(Ordering::Acquire)
    }

    pub fn error(&self) -> Option<String> {
        self.state.error.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn cancel(&self) {
        self.state.cancel.store(true, Ordering::Release);
    }

    pub fn stop(&self) {
        self.cancel();
        let handle = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }
}

// ---------------------------------------------------------------------
// Host tests

#[cfg(test)]
mod tests {
    use super::*;

    fn config_bytes() -> Vec<u8> {
        let mut b = vec![0u8; CONFIG_LEN];
        b[0] = 1;
        b
    }

    fn clip(name: &str) -> String {
        format!("{}/../../tests/clips/{}", env!("CARGO_MANIFEST_DIR"), name)
    }

    #[test]
    fn config_round_trips() {
        let mut b = config_bytes();
        b[1] = 1;
        b[2] = 3;
        b[3] = 1;
        b[4..8].copy_from_slice(&16u32.to_be_bytes());
        b[8..12].copy_from_slice(&9u32.to_be_bytes());
        b[12..16].copy_from_slice(&6u32.to_be_bytes());
        b[16..20].copy_from_slice(&0.5f32.to_bits().to_be_bytes());
        b[20..24].copy_from_slice(&0.25f32.to_bits().to_be_bytes());
        b[72..76].copy_from_slice(&1280u32.to_be_bytes());
        b[80..88].copy_from_slice(&100_000_000i64.to_be_bytes());
        b[88..96].copy_from_slice(&900_000_000i64.to_be_bytes());
        let cfg = RenderConfig::parse(&b).unwrap();
        assert!(cfg.mute);
        assert_eq!(cfg.quarter_turns, 3);
        assert!(cfg.flip_h);
        assert_eq!(cfg.aspect_num, 16);
        assert_eq!(cfg.aspect_den, 9);
        assert_eq!(cfg.filter, 6);
        assert!((cfg.filter_intensity - 0.5).abs() < 1e-6);
        assert!((cfg.adjustments[0] - 0.25).abs() < 1e-6);
        assert_eq!(cfg.max_dim, 1280);
        assert_eq!(cfg.trim_start_ns, 100_000_000);
        assert_eq!(cfg.trim_end_ns, 900_000_000);
        assert!(cfg.look_active());
        assert!(cfg.geometry_active());
        let (s, e) = cfg.trim_range(2_000_000_000);
        assert_eq!((s, e), (100_000_000, 900_000_000));
        assert!(RenderConfig::parse(&b[..40]).is_err());
    }

    #[test]
    fn geometry_dimensions_and_rotation_match() {
        // 2x1 image with distinct pixels: rotate 90 clockwise twice swaps back.
        let src = vec![
            1, 0, 0, 255, 2, 0, 0, 255, // row 0
            3, 0, 0, 255, 4, 0, 0, 255, // row 1
        ];
        let (w, h, buf) = rotate_rgba_cw(src.clone(), 2, 2, 90);
        assert_eq!((w, h), (2, 2));
        // [[1,2],[3,4]] rotated clockwise is [[3,1],[4,2]].
        assert_eq!(buf[0], 3);
        assert_eq!(buf[4], 1);
        assert_eq!(buf[8], 4);
        assert_eq!(buf[12], 2);
        let cfg = RenderConfig::default();
        assert_eq!(geometry_dims(640, 360, 90, &cfg), (360, 640));
        let mut turn = cfg.clone();
        turn.quarter_turns = 1;
        assert_eq!(geometry_dims(640, 360, 90, &turn), (640, 360));
        let mut sq = cfg.clone();
        sq.aspect_num = 1;
        sq.aspect_den = 1;
        assert_eq!(geometry_dims(640, 360, 0, &sq), (360, 360));
        assert_eq!(geometry_dims(360, 640, 0, &sq), (360, 360));
        let mut wide = cfg.clone();
        wide.aspect_num = 16;
        wide.aspect_den = 9;
        assert_eq!(geometry_dims(640, 480, 0, &wide), (640, 360));
        assert_eq!(geometry_dims(480, 640, 0, &wide), (480, 270));
    }

    #[test]
    fn color_pass_matches_edit_engine_expectations() {
        // Neutral config is a no-op.
        let mut px = vec![10, 20, 30, 255, 200, 100, 50, 128];
        let orig = px.clone();
        color_pass_rgba(&mut px, 2, 1, &RenderConfig::default());
        assert_eq!(px, orig);
        // +1 exposure doubles, clamped.
        let mut cfg = RenderConfig::default();
        cfg.adjustments[0] = 1.0;
        let mut px = vec![100, 50, 25, 255, 0, 0, 0, 255];
        color_pass_rgba(&mut px, 2, 1, &cfg);
        assert_eq!(px[0], 200);
        assert_eq!(px[1], 100);
        assert_eq!(px[2], 50);
        assert_eq!(px[7], 255);
        // Mono filter yields equal channels.
        let mut cfg = RenderConfig::default();
        cfg.filter = 4;
        cfg.filter_intensity = 1.0;
        let mut px = vec![200, 100, 50, 255];
        color_pass_rgba(&mut px, 1, 1, &cfg);
        assert_eq!(px[0], px[1]);
        assert_eq!(px[1], px[2]);
    }

    #[test]
    fn fit_encode_dims_respects_units_and_aspect() {
        assert_eq!(fit_encode_dims(1920, 1080), (576, 320));
        assert_eq!(fit_encode_dims(1080, 1920), (320, 576));
        assert_eq!(fit_encode_dims(640, 480), (512, 384));
        assert_eq!(fit_encode_dims(1080, 1080), (576, 576));
        let (w, h) = fit_encode_dims(333, 777);
        assert_eq!(w % 64, 0);
        assert_eq!(h % 64, 0);
        assert!(w <= 576 && h <= 576);
    }

    #[test]
    fn remux_av_copies_samples_and_audio() {
        let src = clip("sample_av.mp4");
        let out = std::env::temp_dir().join("oc_edit_remux_test.mp4");
        let out_str = out.to_string_lossy().to_string();
        let cfg = RenderConfig::default();
        let progress = |_v: u32| {};
        let cancelled = || false;
        export_video(&src, &out_str, &cfg, &progress, &cancelled).unwrap();
        let src_movie = oc_mp4::open(&src).unwrap();
        let out_movie = oc_mp4::open(&out_str).unwrap();
        assert_eq!(out_movie.tracks.len(), 2);
        let sv = src_movie.video_track().unwrap();
        let ov = out_movie.video_track().unwrap();
        assert_eq!(ov.width, sv.width);
        assert_eq!(ov.height, sv.height);
        assert_eq!(ov.stsz, sv.stsz);
        assert_eq!(ov.stss, sv.stss);
        let sa = src_movie.audio_track().unwrap();
        let oa = out_movie.audio_track().unwrap();
        assert_eq!(oa.stsz, sa.stsz);
        // The remuxed file decodes through our player.
        let mut player = Player::open_with_threads(&out_str, 1).unwrap();
        let mut frames = 0;
        while let Some(_) = player.next_video_frame().unwrap() {
            frames += 1;
        }
        assert_eq!(frames, sv.stsz.len());
        let mut audio_samples = 0usize;
        while let Some(chunk) = player.next_audio(4096).unwrap() {
            audio_samples += chunk.frames();
        }
        assert!(audio_samples > 0);
        let _ = std::fs::remove_file(&out);
    }

    #[test]
    fn remux_trim_mute_drops_audio() {
        let src = clip("sample_av.mp4");
        let out = std::env::temp_dir().join("oc_edit_remux_trim_test.mp4");
        let out_str = out.to_string_lossy().to_string();
        let mut cfg = RenderConfig::default();
        cfg.mute = true;
        cfg.trim_start_ns = 1_000_000_000;
        let progress = |_v: u32| {};
        let cancelled = || false;
        // sample_av has a single keyframe, so a 1s trim is not remuxable and
        // falls back to re-encoding; just verify it produces a valid file.
        export_video(&src, &out_str, &cfg, &progress, &cancelled).unwrap();
        let out_movie = oc_mp4::open(&out_str).unwrap();
        assert_eq!(out_movie.tracks.len(), 1);
        let ov = out_movie.video_track().unwrap();
        assert_eq!(ov.sample_entry.as_ref().unwrap().fourcc, *b"hvc1");
        let duration_ns = source_duration_ns(&out_str, &out_movie);
        assert!(duration_ns > 500_000_000 && duration_ns < 1_600_000_000, "duration {duration_ns}");
        let _ = std::fs::remove_file(&out);
    }

    #[test]
    fn reencode_applies_geometry_and_look() {
        let src = clip("b8.mp4");
        let out = std::env::temp_dir().join("oc_edit_reencode_test.mp4");
        let out_str = out.to_string_lossy().to_string();
        let mut cfg = RenderConfig::default();
        cfg.quarter_turns = 1;
        cfg.filter = 4;
        cfg.filter_intensity = 0.8;
        cfg.adjustments[4] = 0.2;
        let progress = |_v: u32| {};
        let cancelled = || false;
        export_video(&src, &out_str, &cfg, &progress, &cancelled).unwrap();
        let movie = oc_mp4::open(&out_str).unwrap();
        let track = movie.video_track().unwrap();
        let entry = track.sample_entry.as_ref().unwrap();
        assert_eq!(entry.fourcc, *b"hvc1");
        assert!(entry.hvc_c.is_some());
        let (w, h) = (track.width, track.height);
        assert!(w % 64 == 0 && h % 64 == 0);
        // 128x96 turned 90 degrees is 96x128 (portrait); the chosen encode
        // dims must be portrait or square.
        assert!(w <= h, "expected portrait encode dims, got {w}x{h}");
        let mut player = Player::open_with_threads(&out_str, 1).unwrap();
        let mut frames = 0;
        while let Some(frame) = player.next_video_frame().unwrap() {
            frames += 1;
            let _ = frame;
        }
        assert!(frames >= 1);
        let info = player.info();
        assert!(info.duration_ns > 0);
        let _ = std::fs::remove_file(&out);
    }

    #[test]
    fn export_job_reports_progress() {
        let src = clip("h264probe.mp4");
        let out = std::env::temp_dir().join("oc_edit_job_test.mp4");
        let out_str = out.to_string_lossy().to_string();
        let cfg = RenderConfig::default();
        let job = ExportState::start(src, out_str, cfg);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while job.progress() >= 0 && job.progress() < 1000 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(job.progress(), 1000, "error {:?}", job.error());
        job.stop();
        assert!(out.exists());
        let _ = std::fs::remove_file(&out);
    }
}
