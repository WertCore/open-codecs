//! Still-image bridge for the JNI layer: `oc-image` behind the same
//! packed v2 buffer layout Kotlin already parses for HEIC.
//!
//! Decodes PNG / JPEG / GIF / BMP / WebP (first frame) to RGBA with the
//! same longest-edge box-downscale cap as [`crate::decode_heif_capped`],
//! and encodes RGBA to PNG / baseline JPEG so the app never needs a
//! platform image codec.

use crate::{downscale_rgba, DecodedImage};

/// Longest edge accepted by the encoders (keeps `w * h * 4` in range).
pub const MAX_ENCODE_DIM: u32 = 32768;

/// Decode any `oc-image` format to packed RGBA, downscaling so the
/// longest edge is at most `max_dim` (`0` = no cap).  A JPEG that is
/// much larger is decoded at a fraction of its size to begin with.
pub fn decode_image_capped(bytes: &[u8], max_dim: u32) -> Result<DecodedImage, String> {
    let fail = |e: oc_image::Error| format!("IMAGE_INVALID: {e}");
    let image = oc_image::decode_near(bytes, max_dim as usize).map_err(fail)?;
    let (full_width, full_height) = match oc_image::sniff(bytes) {
        Some(oc_image::Format::Jpeg) => oc_image::image_size(bytes).map_err(fail)?,
        _ => (image.width, image.height),
    };
    let size = |v: usize| u32::try_from(v).map_err(|_| "IMAGE_INVALID: too large");
    let (original_width, original_height) = (size(full_width)?, size(full_height)?);
    let (decoded_width, decoded_height) = (size(image.width)?, size(image.height)?);
    if decoded_width == 0 || decoded_height == 0 {
        return Err("IMAGE_INVALID: zero dimensions".into());
    }
    let expected = image
        .width
        .checked_mul(image.height)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "IMAGE_INVALID: dimensions overflow".to_string())?;
    if image.rgba.len() != expected {
        return Err("IMAGE_INVALID: pixel buffer size mismatch".into());
    }
    let (width, height, mut rgba) =
        downscale_rgba(decoded_width, decoded_height, image.rgba, max_dim);
    if let Some(profile) = oc_image::icc_profile(bytes) {
        to_srgb(&mut rgba, &profile);
    }
    Ok(DecodedImage {
        width,
        height,
        original_width,
        original_height,
        has_alpha: image.has_alpha,
        downscaled: width != original_width || height != original_height,
        rgba,
        gain_map: None,
    })
}

/// Converts colours as their profile says, such as those of Display P3 in photos
/// and screenshots. They stay as they are for sRGB, and for profiles of a kind
/// that cannot be read.
fn to_srgb(rgba: &mut [u8], profile: &[u8]) {
    const PROBES: [[u8; 4]; 5] =
        [[255, 0, 0, 0], [0, 255, 0, 0], [0, 0, 255, 0], [128, 128, 128, 0], [200, 120, 60, 0]];
    let mut probes = PROBES.concat();
    if oc_heif::icc::convert::<4>(&mut probes, profile).is_err() {
        return;
    }
    if probes.iter().zip(PROBES.iter().flatten()).any(|(a, b)| a.abs_diff(*b) > 2) {
        // It has worked once, and does again.
        let _ = oc_heif::icc::convert::<4>(rgba, profile);
    }
}

fn check_rgba(width: i32, height: i32, rgba: &[u8]) -> Result<(usize, usize), String> {
    if width <= 0 || height <= 0 {
        return Err("IMAGE_INVALID: invalid dimensions".into());
    }
    let (w, h) = (width as u32, height as u32);
    if w > MAX_ENCODE_DIM || h > MAX_ENCODE_DIM {
        return Err("IMAGE_INVALID: dimensions exceed the encoder limit".into());
    }
    let expected = (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "IMAGE_INVALID: dimensions overflow".to_string())?;
    if rgba.len() != expected {
        return Err(format!(
            "IMAGE_INVALID: expected {expected} RGBA bytes, got {}",
            rgba.len()
        ));
    }
    Ok((w as usize, h as usize))
}

/// Encode the pixels of an Android bitmap, with premultiplied alpha, as an
/// 8-bit RGBA PNG.
pub fn encode_png_rgba(width: i32, height: i32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let (w, h) = check_rgba(width, height, rgba)?;
    if rgba.chunks_exact(4).all(|px| px[3] == 255) {
        return Ok(oc_image::encode_png_rgba(w, h, rgba));
    }
    let mut straight = rgba.to_vec();
    for px in straight.chunks_exact_mut(4) {
        let alpha = px[3] as u32;
        for v in &mut px[..3] {
            *v = (*v as u32 * 255 + alpha / 2).checked_div(alpha).unwrap_or(0).min(255) as u8;
        }
    }
    Ok(oc_image::encode_png_rgba(w, h, &straight))
}

/// Encode the pixels of an Android bitmap, on white where it is transparent, as
/// a baseline 4:4:4 JPEG; `quality` is clamped to 1..=100.
pub fn encode_jpeg_rgba(
    width: i32,
    height: i32,
    rgba: &[u8],
    quality: i32,
) -> Result<Vec<u8>, String> {
    let (w, h) = check_rgba(width, height, rgba)?;
    let q = quality.clamp(1, 100) as u8;
    if rgba.chunks_exact(4).all(|px| px[3] == 255) {
        return Ok(oc_image::encode_jpeg_rgba(w, h, rgba, q));
    }
    let mut opaque = rgba.to_vec();
    for px in opaque.chunks_exact_mut(4) {
        let white = 255 - px[3];
        for v in &mut px[..3] {
            *v = v.saturating_add(white);
        }
    }
    Ok(oc_image::encode_jpeg_rgba(w, h, &opaque, q))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_png() -> Vec<u8> {
        // 2x1 opaque red/blue via our own encoder.
        let rgba = [255u8, 0, 0, 255, 0, 0, 255, 255];
        oc_image::encode_png_rgba(2, 1, &rgba)
    }

    #[test]
    fn decodes_png_with_v2_header_fields_and_cap() {
        let bytes = tiny_png();
        let full = decode_image_capped(&bytes, 0).unwrap();
        assert_eq!((full.width, full.height), (2, 1));
        assert_eq!((full.original_width, full.original_height), (2, 1));
        assert!(!full.downscaled && !full.was_downscaled());
        // `has_alpha` reports an alpha channel actually carrying non-255.
        assert!(!full.has_alpha);
        assert_eq!(&full.rgba[0..4], &[255, 0, 0, 255]);
        let translucent = oc_image::encode_png_rgba(2, 1, &[255, 0, 0, 128, 0, 0, 255, 255]);
        assert!(decode_image_capped(&translucent, 0).unwrap().has_alpha);
        let capped = decode_image_capped(&bytes, 1).unwrap();
        assert_eq!((capped.width, capped.height), (1, 1));
        assert_eq!((capped.original_width, capped.original_height), (2, 1));
        assert!(capped.downscaled && capped.was_downscaled());
        assert_eq!(capped.rgba.len(), 4);
    }

    #[test]
    fn rejects_garbage_and_unsupported_formats() {
        assert!(decode_image_capped(b"not an image", 0).is_err());
        assert!(decode_image_capped(b"", 0).is_err());
    }

    #[test]
    fn png_roundtrip_is_lossless() {
        let rgba: Vec<u8> =
            (0..5 * 3 * 4).map(|i| if i % 4 == 3 { 255 } else { (i * 7) as u8 }).collect();
        let png = encode_png_rgba(5, 3, &rgba).unwrap();
        let back = decode_image_capped(&png, 0).unwrap();
        assert_eq!((back.width, back.height), (5, 3));
        assert_eq!(back.rgba, rgba);
    }

    #[test]
    fn transparent_pixels_survive_a_bitmap() {
        let png = oc_image::encode_png_rgba(2, 1, &[200, 100, 0, 128, 9, 9, 9, 0]);
        let decoded = decode_image_capped(&png, 0).unwrap();
        let bitmap = crate::pack(&decoded)[19..].to_vec();
        assert_eq!(bitmap, [100, 50, 0, 128, 0, 0, 0, 0]);
        let again = encode_png_rgba(2, 1, &bitmap).unwrap();
        let back = decode_image_capped(&again, 0).unwrap().rgba;
        assert!(back[0].abs_diff(200) <= 1 && back[1].abs_diff(100) <= 1);
        assert_eq!((back[2], back[3], back[7]), (0, 128, 0));
        // A JPEG has no alpha: transparent is white.
        let jpeg = encode_jpeg_rgba(1, 1, &[0, 0, 0, 0], 95).unwrap();
        assert!(decode_image_capped(&jpeg, 0).unwrap().rgba[0] > 250);
    }

    #[test]
    fn jpeg_encode_decodes_and_clamps_quality() {
        let rgba = vec![200u8; 16 * 16 * 4];
        let jpg = encode_jpeg_rgba(16, 16, &rgba, 250).unwrap();
        assert_eq!(&jpg[0..2], &[0xff, 0xd8]);
        let back = decode_image_capped(&jpg, 0).unwrap();
        assert_eq!((back.width, back.height), (16, 16));
        assert!(!back.has_alpha);
        let low = encode_jpeg_rgba(16, 16, &rgba, -5).unwrap();
        assert_eq!(&low[0..2], &[0xff, 0xd8]);
    }

    #[test]
    fn encoder_validates_dimensions_and_length() {
        assert!(encode_png_rgba(0, 1, &[]).is_err());
        assert!(encode_png_rgba(2, 1, &[0u8; 4]).is_err());
        assert!(encode_jpeg_rgba(1, 1, &[0u8; 3], 90).is_err());
        assert!(encode_png_rgba(MAX_ENCODE_DIM as i32 + 1, 1, &[]).is_err());
    }
}
