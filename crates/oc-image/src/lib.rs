//! Dependency-free still-image codecs written from their specifications:
//! PNG (ISO/IEC 15948), baseline/progressive JPEG (ITU-T T.81), GIF87a/89a,
//! BMP and WebP (lossy VP8 via `oc-vp8`, lossless VP8L).  Also carries
//! PNG and baseline JPEG encoders so the Android app never needs a
//! platform codec for still images.

pub mod bmp;
pub mod encode;
pub mod gif;
pub mod inflate;
pub mod jpeg;
pub mod png;
pub mod webp;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(pub String);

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

/// A decoded still image as tightly packed 8-bit RGBA.
#[derive(Clone, Debug)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
    pub has_alpha: bool,
}

impl Image {
    pub fn pixel(&self, x: usize, y: usize) -> [u8; 4] {
        let at = (y * self.width + x) * 4;
        [self.rgba[at], self.rgba[at + 1], self.rgba[at + 2], self.rgba[at + 3]]
    }
}

/// Format sniffing from the leading bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Png,
    Jpeg,
    Gif,
    Bmp,
    Webp,
}

pub fn sniff(data: &[u8]) -> Option<Format> {
    if png::is_png(data) {
        Some(Format::Png)
    } else if jpeg::is_jpeg(data) {
        Some(Format::Jpeg)
    } else if gif::is_gif(data) {
        Some(Format::Gif)
    } else if bmp::is_bmp(data) {
        Some(Format::Bmp)
    } else if webp::is_webp(data) {
        Some(Format::Webp)
    } else {
        None
    }
}

/// Decode any supported still image to RGBA.
pub fn decode(data: &[u8]) -> Result<Image> {
    match sniff(data) {
        Some(Format::Png) => png::decode(data),
        Some(Format::Jpeg) => jpeg::decode(data),
        Some(Format::Gif) => gif::decode(data),
        Some(Format::Bmp) => bmp::decode(data),
        Some(Format::Webp) => webp::decode(data),
        None => Err("image: unsupported format".into()),
    }
}

/// Decode to about the size that is shown: a JPEG whose longest edge is well over
/// `max_dim` is decoded at 1/2, 1/4 or 1/8 of its size, which is much faster.
/// Other formats, and 0, give the full size. The result can still be larger than
/// `max_dim`; [`image_size`] has the original size.
pub fn decode_near(data: &[u8], max_dim: usize) -> Result<Image> {
    match sniff(data) {
        Some(Format::Jpeg) => jpeg::decode_near(data, max_dim),
        _ => decode(data),
    }
}

/// Return (width, height) without decoding pixels.
pub fn image_size(data: &[u8]) -> Result<(usize, usize)> {
    match sniff(data) {
        Some(Format::Png) => png::image_size(data),
        Some(Format::Jpeg) => jpeg::image_size(data),
        Some(Format::Gif) => {
            if data.len() < 10 {
                return Err("gif: truncated".into());
            }
            let w = u16::from_le_bytes([data[6], data[7]]) as usize;
            let h = u16::from_le_bytes([data[8], data[9]]) as usize;
            if w == 0 || h == 0 {
                return Err("gif: zero dimensions".into());
            }
            Ok((w, h))
        }
        Some(Format::Bmp) => {
            if data.len() < 26 {
                return Err("bmp: truncated".into());
            }
            let w = i32::from_le_bytes(data[18..22].try_into().unwrap()).unsigned_abs() as usize;
            let h = i32::from_le_bytes(data[22..26].try_into().unwrap()).unsigned_abs() as usize;
            if w == 0 || h == 0 {
                return Err("bmp: zero dimensions".into());
            }
            Ok((w, h))
        }
        Some(Format::Webp) => {
            if data.len() >= 30 && &data[12..16] == b"VP8X" {
                let w = 1 + (data[24] as usize | (data[25] as usize) << 8 | (data[26] as usize) << 16);
                let h = 1 + (data[27] as usize | (data[28] as usize) << 8 | (data[29] as usize) << 16);
                return Ok((w, h));
            }
            if data.len() >= 30 && &data[12..16] == b"VP8 " {
                let d = &data[20..];
                if d.len() >= 10 && d[3] == 0x9d && d[4] == 0x01 && d[5] == 0x2a {
                    let w = (d[6] as usize | (d[7] as usize) << 8) & 0x3fff;
                    let h = (d[8] as usize | (d[9] as usize) << 8) & 0x3fff;
                    return Ok((w, h));
                }
            }
            if data.len() >= 25 && &data[12..16] == b"VP8L" {
                let bits = u32::from_le_bytes(data[21..25].try_into().unwrap());
                let w = ((bits & 0x3fff) + 1) as usize;
                let h = (((bits >> 14) & 0x3fff) + 1) as usize;
                return Ok((w, h));
            }
            Err("webp: no image size".into())
        }
        None => Err("image: unsupported format".into()),
    }
}

/// Re-export the encoders.
pub use encode::{encode_jpeg_rgba, encode_png_rgb, encode_png_rgba};
