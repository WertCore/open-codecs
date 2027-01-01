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

/// The pixels of a picture of this size, or an error if there are too many.
fn area(width: usize, height: usize) -> Result<usize> {
    oc_media::picture_area(width, height).ok_or_else(|| "the picture is too large".into())
}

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

/// Profiles have a few KB, or some hundred for printers.
const MAX_PROFILE: usize = 4 << 20;

/// The ICC profile in a PNG, JPEG or WebP file. The decoders do not apply it.
pub fn icc_profile(data: &[u8]) -> Option<Vec<u8>> {
    let word = |at: usize| data.get(at..at.checked_add(4)?)?.try_into().ok();
    match sniff(data)? {
        Format::Png => {
            let mut at = 8;
            loop {
                let size = u32::from_be_bytes(word(at)?) as usize;
                let body = data.get(at + 8..(at + 8).checked_add(size)?)?;
                match &word(at + 4)? {
                    b"iCCP" => {
                        // A name, its end, and the kind of compression.
                        let name = body.iter().position(|&b| b == 0)?;
                        let (profile, whole) = inflate::zlib_decode_at_most(body.get(name + 2..)?, MAX_PROFILE).ok()?;
                        return whole.then_some(profile);
                    }
                    b"PLTE" | b"IDAT" | b"IEND" => return None,
                    _ => at += size + 12,
                }
            }
        }
        Format::Jpeg => {
            // In parts, each with its number and the number of all.
            const NAME: &[u8] = b"ICC_PROFILE\0";
            let mut parts = Vec::new();
            let mut pos = 2;
            while let Some((marker, segment)) = jpeg::next_marker(data, &mut pos) {
                match (marker, segment) {
                    (0xda | 0xd9, _) => break,
                    (0xe2, Some(segment)) => {
                        if let Some([number, _, part @ ..]) = segment.strip_prefix(NAME) {
                            parts.push((*number, part));
                        }
                    }
                    _ => {}
                }
            }
            parts.sort_by_key(|&(number, _)| number);
            let profile: Vec<u8> = parts.into_iter().flat_map(|(_, part)| part).copied().collect();
            Some(profile).filter(|profile| !profile.is_empty())
        }
        Format::Webp => {
            let size = u32::from_le_bytes(word(16)?) as usize;
            let at = (&word(12)? == b"VP8X").then_some(20 + size + size % 2)?;
            let size = u32::from_le_bytes(word(at + 4)?) as usize;
            // The profile comes before all other parts.
            (&word(at)? == b"ICCP").then(|| data.get(at + 8..(at + 8).checked_add(size)?).map(<[u8]>::to_vec))?
        }
        _ => None,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiles_are_found_in_all_formats() {
        let profile: Vec<u8> = (0..300u32).map(|v| (v * 7) as u8).collect();
        let png = encode_png_rgba(1, 1, &[1, 2, 3, 255]);
        assert_eq!(icc_profile(&png), None);
        // Not compressed, in one block.
        let mut zlib = vec![0x78, 1, 1];
        zlib.extend((profile.len() as u16).to_le_bytes());
        zlib.extend((!(profile.len() as u16)).to_le_bytes());
        zlib.extend(&profile);
        zlib.extend(inflate::adler32(&profile).to_be_bytes());
        let mut chunk = ((zlib.len() + 3) as u32).to_be_bytes().to_vec();
        chunk.extend(b"iCCPa\0\0");
        chunk.extend(&zlib);
        chunk.extend([0; 4]);
        let with = [&png[..33], &chunk, &png[33..]].concat();
        assert_eq!(icc_profile(&with), Some(profile.clone()));
        // One that expands to more than any profile has.
        let zlib = inflate::tests::zlib_zeros(1 << 30);
        assert!(zlib.len() < 9 << 20);
        let chunk = [&((zlib.len() + 3) as u32).to_be_bytes()[..], b"iCCPa\0\0", &zlib, &[0; 4]].concat();
        assert_eq!(icc_profile(&[&png[..33], &chunk, &png[33..]].concat()), None);

        let jpeg = encode_jpeg_rgba(1, 1, &[1, 2, 3, 255], 90);
        assert_eq!(icc_profile(&jpeg), None);
        let part = |number: u8, data: &[u8]| {
            let size = (data.len() + 16) as u16;
            [&[0xFF, 0xE2][..], &size.to_be_bytes(), b"ICC_PROFILE\0", &[number, 2], data].concat()
        };
        let with = [&jpeg[..2], &part(2, &profile[100..]), &part(1, &profile[..100]), &jpeg[2..]].concat();
        assert_eq!(icc_profile(&with), Some(profile.clone()));

        let mut webp = b"RIFF\0\0\0\0WEBPVP8X\x0a\0\0\0".to_vec();
        webp.extend([0; 10]);
        webp.extend(b"ICCP");
        webp.extend((profile.len() as u32).to_le_bytes());
        webp.extend(&profile);
        assert_eq!(icc_profile(&webp), Some(profile));
        for file in [with, webp] {
            for len in 0..file.len() {
                icc_profile(&file[..len]);
            }
        }
    }

    /// The frame that is decoded is the one whose size is known, whatever else
    /// looks like a frame.
    #[test]
    fn a_jpeg_has_one_size() {
        let small = encode_jpeg_rgba(8, 8, &[9; 256], 90);
        let large = encode_jpeg_rgba(64, 48, &[200; 64 * 48 * 4], 90);
        // Stray bytes that could be read as a segment around all of the header,
        // up to another picture after the end of the first.
        let to_small = (large.len() - 2) as u16;
        let stray = [&[0xFF, 0][..], &(to_small + 2).to_be_bytes()].concat();
        let file = [&large[..2], &stray, &large[2..], &small[2..]].concat();
        let image = decode(&file).unwrap();
        assert_eq!(image_size(&file).unwrap(), (image.width, image.height));
        assert_eq!((image.width, image.height), (64, 48));
        assert!(jpeg::decode_at_most(&file, 64 * 48).is_ok());
        assert!(jpeg::decode_at_most(&file, 64 * 48 - 1).is_err());
        // A frame of a kind that is not decoded does not count either.
        let sof = file.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
        let mut other = file;
        other[sof + 1] = 0xC9;
        assert!(decode(&other).is_err());
    }
}
