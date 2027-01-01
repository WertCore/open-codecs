//! Android JNI bridge for `oc-heif`.
//!
//! The platform-independent core ([`decode_heif`]) turns HEIF/HEIC
//! bytes into packed 8-bit RGBA plus dimensions and an alpha flag, and
//! is exercised by host `cargo test` without any Android SDK.  The JNI
//! entry points in [`jni`] are a thin hand-rolled glue layer (zero
//! external crates) that packs the core result behind a 19-byte v2
//! header for Kotlin:
//!
//! ```text
//! offset 0      header version (2)
//! offset 1..5   width  (big-endian u32, after any downscale)
//! offset 5..9   height (big-endian u32, after any downscale)
//! offset 9..13  original width  (big-endian u32, pre-downscale)
//! offset 13..17 original height (big-endian u32, pre-downscale)
//! offset 17     has_alpha (0 = opaque-filled, 1 = decoded alpha)
//! offset 18     downscaled (0 = full size, 1 = box-downscaled)
//! offset 19..   width * height * 4 RGBA bytes, row-major, with
//!               colours multiplied by alpha
//! ```
//!
//! Downscaling (review M1): `oc-heif` decodes the full HEVC frame
//! internally — there is no partial/sample-size decode — so the peak
//! native allocation is still the full RGB vector.  Capping the
//! longest edge (default [`DEFAULT_MAX_DIM`] = 4096) *before* the JNI
//! return keeps the Java `byte[]` copy and the `ARGB_8888` Bitmap at
//! `<= 4096 * 4096 * 4` = 64 MiB each instead of ~192 MiB for a 48 MP
//! photo, and Kotlin additionally catches `OutOfMemoryError` as a
//! named error state rather than crashing.
//!
//! The crate also bridges the pure-Rust `oc-player` playback core
//! (MP4/Matroska/WebM/WAV demux + AVC/HEVC/AV1/VP8/VP9/VVC video and
//! AAC/MP3 audio decode) for the viewer's video pages; see [`playback`]
//! for the packed info / video-frame / audio-chunk wire formats.
//!
//! Errors are thrown as `java.lang.IllegalArgumentException` whose
//! message starts with a named kind, e.g.
//! `HEIC_UNSUPPORTED[brotli]: unci brotli compression is not supported`,
//! so the viewer can show exactly which HEIF tail was rejected instead
//! of a generic failure.  Orientation (`irot`/`imir`/`clap`) is already
//! applied by `oc-heif`; Kotlin must not apply EXIF rotation again.

pub mod export;
pub mod grade;
pub mod gainmap;
pub mod hdr_photo;
pub mod image;
mod jni;
pub mod light;
pub mod motion;
pub mod mp4_writer;
#[cfg(target_os = "android")]
pub mod native;
mod packets;
pub mod playback;
mod sound;
mod trim;
mod trim_avc;
mod trim_hevc;
pub mod video_edit;

use oc_media::hdr::GainMap;

/// Longest edge of a gain map for the screen; most have less to begin with.
const GAIN_MAP_MAX_DIM: u32 = 1440;

/// Default cap on the longest edge of a decoded image handed to
/// Kotlin (review M1).  `0` passed to [`decode_heif_capped`] means
/// "no cap"; Kotlin always passes an explicit cap.
pub const DEFAULT_MAX_DIM: u32 = 4096;

/// A decoded still image ready to hand to Kotlin/Android `Bitmap`.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedImage {
    /// Width after any downscale (`== original_width` when uncapped).
    pub width: u32,
    /// Height after any downscale (`== original_height` when uncapped).
    pub height: u32,
    /// Width of the fully decoded frame before downscaling.
    pub original_width: u32,
    /// Height of the fully decoded frame before downscaling.
    pub original_height: u32,
    /// `true` when a decoded auxiliary alpha channel was present.
    pub has_alpha: bool,
    /// `true` when [`downscale_rgba`] reduced the image.
    pub downscaled: bool,
    /// `width * height * 4` bytes in RGBA order.
    pub rgba: Vec<u8>,
    /// What shows it in HDR, if that was asked for and the file has it.
    pub gain_map: Option<GainMap>,
}

impl DecodedImage {
    /// `true` when the (possibly downscaled) dimensions differ from
    /// the original decoded dimensions.
    pub fn was_downscaled(&self) -> bool {
        self.downscaled || self.width != self.original_width || self.height != self.original_height
    }
}

/// A named decode failure.  `kind` is a stable machine-readable label
/// (see [`classify`]); `message` is the human-readable `oc-heif` text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// The file uses a HEIF feature `oc-heif` rejects by name.
    Unsupported { kind: &'static str, message: String },
    /// The file is malformed or not a HEIF file at all.
    Invalid(String),
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DecodeError::Unsupported { kind, message } => {
                write!(f, "HEIC_UNSUPPORTED[{kind}]: {message}")
            }
            DecodeError::Invalid(message) => write!(f, "HEIC_INVALID: {message}"),
        }
    }
}

impl std::error::Error for DecodeError {}

/// Classify an `oc-heif` error message into a stable kind label.
///
/// The unsupported tails the viewer names explicitly are brotli generic
/// compression, `uncC` block packing, `msf1` image sequences, ICC colour
/// management and `mini` HDR/gain-map images; anything else containing
/// "unsupported"/"not supported" is reported generically, and the rest
/// is treated as an invalid file.
pub fn classify(message: &str) -> &'static str {
    let lower = message.to_ascii_lowercase();
    if lower.contains("brotli") {
        "brotli"
    } else if lower.contains("block_size") || lower.contains("block packing") {
        "uncC-block"
    } else if lower.contains("mini") && (lower.contains("hdr") || lower.contains("gain")) {
        "mini-hdr"
    } else if lower.contains("'msf1'") || lower.contains("msf1 ") || lower.contains("msf1\"") {
        // Tightened (review m2): a bare "sequence" substring also
        // matched AV1 "sequence header" parse errors from oc-heif,
        // which are corrupt-input errors, not msf1 sequences. Only
        // the msf1 item-type name itself counts.
        "msf1-sequence"
    } else if lower.contains("icc profile") || lower.contains("icc_colour") || lower.contains("icc color") {
        // No oc-heif error currently contains "icc" (review m3): the
        // mini parser handles `icc_flag` internally. Keep the tail
        // named for future errors, but match the full phrase so
        // unrelated substrings cannot trip it, and do not claim in
        // docs that oc-heif rejects ICC files by this name today.
        "icc"
    } else if lower.contains("unsupported") || lower.contains("not supported") {
        "unsupported-feature"
    } else {
        "invalid"
    }
}

/// Target dimensions for capping the longest edge at `max_dim`
/// (`0` = no cap).  Aspect ratio is preserved; both sides are at
/// least 1 and neither exceeds `max_dim`.
pub fn capped_dimensions(width: u32, height: u32, max_dim: u32) -> (u32, u32) {
    if max_dim == 0 || width == 0 || height == 0 || width.max(height) <= max_dim {
        return (width, height);
    }
    let longest = width.max(height) as f64;
    let scale = max_dim as f64 / longest;
    let w = (((width as f64 * scale).round() as u32).max(1)).min(max_dim);
    let h = (((height as f64 * scale).round() as u32).max(1)).min(max_dim);
    (w, h)
}

/// Box-average downscale of packed RGBA.  Each destination pixel is
/// the average of the source rectangle it covers (rectangles form a
/// partition of the source, so every source pixel is read exactly
/// once); odd sizes and non-integer ratios are handled by the
/// floor-partition, with a guarantee of at least one source pixel
/// per destination pixel.  Alpha is averaged like any other channel,
/// so a fully transparent region stays transparent and an opaque
/// region stays opaque.  Returns the input unchanged when the image
/// already fits `max_dim` (or `max_dim == 0`).
pub fn downscale_rgba(width: u32, height: u32, rgba: Vec<u8>, max_dim: u32) -> (u32, u32, Vec<u8>) {
    downscale::<4>(width, height, rgba, max_dim)
}

/// [`downscale_rgba`] for `N` channels.
fn downscale<const N: usize>(
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    max_dim: u32,
) -> (u32, u32, Vec<u8>) {
    let (dst_w, dst_h) = capped_dimensions(width, height, max_dim);
    if dst_w == width && dst_h == height {
        return (width, height, pixels);
    }
    let (w, h) = (width as usize, height as usize);
    let (out_w, out_h) = (dst_w as usize, dst_h as usize);
    debug_assert_eq!(pixels.len(), w * h * N);
    let mut out = vec![0u8; out_w * out_h * N];
    // Where the source columns of each destination column end.
    let ends: Vec<usize> = (1..=out_w).map(|x| x * w / out_w).collect();
    let mut sums = vec![[0u32; N]; out_w];
    for (dy, out) in out.chunks_exact_mut(out_w * N).enumerate() {
        let (y0, y1) = (dy * h / out_h, (dy + 1) * h / out_h);
        sums.fill([0; N]);
        for row in pixels[y0 * w * N..y1 * w * N].chunks_exact(w * N) {
            let mut x0 = 0;
            for (sum, &x1) in sums.iter_mut().zip(&ends) {
                for px in row[x0 * N..x1 * N].chunks_exact(N) {
                    for (sum, &v) in sum.iter_mut().zip(px) {
                        *sum += v as u32;
                    }
                }
                x0 = x1;
            }
        }
        let mut x0 = 0;
        for ((px, sum), &x1) in out.chunks_exact_mut(N).zip(&sums).zip(&ends) {
            let n = ((x1 - x0) * (y1 - y0)) as u32;
            for (out, &sum) in px.iter_mut().zip(sum) {
                *out = ((sum + n / 2) / n) as u8;
            }
            x0 = x1;
        }
    }
    (dst_w, dst_h, out)
}

/// Up to this cap an embedded thumbnail will do, if it is not much smaller.
const THUMBNAIL_MAX_DIM: u32 = 640;

/// Decode HEIF/HEIC bytes to packed RGBA, downscaling so the longest
/// edge is at most `max_dim` (`0` = no cap).  This is the whole
/// surface the Kotlin side needs; rotation/mirroring/clean-aperture
/// are applied by `oc-heif` exactly as in the desktop `ocheic` tool.
///
/// For small caps the thumbnail that phones store next to the photo is
/// used when it has at least 5/8 of the pixels wanted on the longest
/// edge; the photo itself can only be decoded as a whole.
pub fn decode_heif_capped(bytes: &[u8], max_dim: u32) -> Result<DecodedImage, DecodeError> {
    if (1..=THUMBNAIL_MAX_DIM).contains(&max_dim) {
        // Whatever is wrong with a thumbnail, the photo can still be fine.
        if let Ok(Some(thumbnail)) = oc_heif::decode_thumbnail(bytes, max_dim as usize * 5 / 8) {
            let original = (thumbnail.full_width as u32, thumbnail.full_height as u32);
            return Ok(capped(thumbnail.image, original, max_dim));
        }
    }
    let image = oc_heif::decode(bytes).map_err(named)?;
    let original = (image.width as u32, image.height as u32);
    Ok(capped(image, original, max_dim))
}

/// [`decode_heif_capped`] of the photo itself, with its gain map.
pub fn decode_heif_hdr(bytes: &[u8], max_dim: u32) -> Result<DecodedImage, DecodeError> {
    let (image, gain_map) = oc_heif::decode_with_gain_map(bytes).map_err(named)?;
    let original = (image.width as u32, image.height as u32);
    let mut decoded = capped(image, original, max_dim);
    decoded.gain_map = gain_map.map(smaller_gain_map);
    Ok(decoded)
}

/// [`image::decode_image_capped`] with the gain map of a JPEG file.
pub fn decode_image_hdr(bytes: &[u8], max_dim: u32) -> Result<DecodedImage, String> {
    let mut decoded = image::decode_image_capped(bytes, max_dim)?;
    decoded.gain_map = gainmap::of_jpeg(bytes).map(smaller_gain_map);
    Ok(decoded)
}

fn smaller_gain_map(map: GainMap) -> GainMap {
    let (width, height, rgb) = downscale::<3>(map.width as u32, map.height as u32, map.rgb, GAIN_MAP_MAX_DIM);
    GainMap { width: width as usize, height: height as usize, rgb, info: map.info }
}

fn named(error: oc_heif::Error) -> DecodeError {
    let message = error.0;
    let kind = classify(&message);
    if kind == "invalid" {
        DecodeError::Invalid(message)
    } else {
        DecodeError::Unsupported { kind, message }
    }
}

fn capped(image: oc_heif::Image, original: (u32, u32), max_dim: u32) -> DecodedImage {
    let (width, height) = (image.width as u32, image.height as u32);
    let has_alpha = image.alpha.is_some();
    let (width, height, rgba) = if has_alpha {
        downscale_rgba(width, height, image.to_rgba().rgba, max_dim)
    } else {
        // An opaque picture is made smaller before it gets the fourth channel.
        let (width, height, rgb) = downscale::<3>(width, height, image.rgb, max_dim);
        let mut rgba = vec![255u8; width as usize * height as usize * 4];
        for (out, px) in rgba.chunks_exact_mut(4).zip(rgb.chunks_exact(3)) {
            out[..3].copy_from_slice(px);
        }
        (width, height, rgba)
    };
    DecodedImage {
        width,
        height,
        original_width: original.0,
        original_height: original.1,
        has_alpha,
        downscaled: (width, height) != original,
        rgba,
        gain_map: None,
    }
}

/// Decode with the default cap ([`DEFAULT_MAX_DIM`]).
pub fn decode_heif(bytes: &[u8]) -> Result<DecodedImage, DecodeError> {
    decode_heif_capped(bytes, DEFAULT_MAX_DIM)
}

/// Pack a decoded image for the JNI boundary: 19-byte v2 header
/// (version, width BE, height BE, original width BE, original
/// height BE, has_alpha byte, downscaled byte) followed by RGBA, with
/// premultiplied alpha as an Android bitmap has it.
///
/// A gain map follows if there is one: width and height, 17 numbers (f32) and
/// opaque RGBA. The numbers are the smallest and the largest gain, the gamma and
/// the offsets for SDR and HDR, all for three channels, and how much brighter
/// than white the screen must get for the map to begin and to reach its full
/// effect. Gains are factors here and not logarithms.
pub fn pack(decoded: &DecodedImage) -> Vec<u8> {
    let mut out = Vec::with_capacity(19 + decoded.rgba.len());
    out.push(2u8);
    out.extend_from_slice(&decoded.width.to_be_bytes());
    out.extend_from_slice(&decoded.height.to_be_bytes());
    out.extend_from_slice(&decoded.original_width.to_be_bytes());
    out.extend_from_slice(&decoded.original_height.to_be_bytes());
    out.push(u8::from(decoded.has_alpha));
    out.push(u8::from(decoded.was_downscaled()));
    out.extend_from_slice(&decoded.rgba);
    if decoded.has_alpha {
        premultiply(&mut out[19..]);
    }
    if let Some(map) = &decoded.gain_map {
        out.extend_from_slice(&(map.width as u32).to_be_bytes());
        out.extend_from_slice(&(map.height as u32).to_be_bytes());
        let info = &map.info;
        let (min, max) = (info.min.map(f32::exp2), info.max.map(f32::exp2));
        let capacity = [info.capacity_min.exp2(), info.capacity_max.exp2()];
        for v in [min, max, info.gamma, info.offset_sdr, info.offset_hdr].concat().iter().chain(&capacity) {
            out.extend_from_slice(&v.to_be_bytes());
        }
        out.extend(map.rgb.chunks_exact(3).flat_map(|px| [px[0], px[1], px[2], 255]));
    }
    out
}

/// Android bitmaps hold colours multiplied by their alpha.
fn premultiply(rgba: &mut [u8]) {
    for px in rgba.chunks_exact_mut(4) {
        let alpha = px[3] as u32;
        for v in &mut px[..3] {
            *v = ((*v as u32 * alpha + 127) / 255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_named_unsupported_tails() {
        assert_eq!(classify("unci brotli compression is not supported"), "brotli");
        assert_eq!(classify("unci block_size is not supported"), "uncC-block");
        assert_eq!(
            classify("mini box with HDR/gain map is not supported"),
            "mini-hdr"
        );
        assert_eq!(classify("unsupported HEIF primary item type 'msf1'"), "msf1-sequence");
        assert_eq!(classify("unsupported HEIF alpha item type 'xyz'"), "unsupported-feature");
        assert_eq!(classify("file is too short to be HEIF"), "invalid");
        // Review m2: AV1 sequence-header parse failures are corrupt
        // input, NOT msf1 sequences.
        assert_eq!(classify("AV1 sequence header: invalid"), "invalid");
        assert_eq!(classify("AV1 frame before the sequence header"), "invalid");
        // Review m3: only the full ICC phrase trips the icc tail.
        assert_eq!(classify("unsupported icc profile in colr"), "icc");
        assert_eq!(classify("mini icc_flag set"), "invalid");
    }

    #[test]
    fn capped_dimensions_preserve_aspect_and_cap() {
        assert_eq!(capped_dimensions(64, 48, 4096), (64, 48));
        assert_eq!(capped_dimensions(8000, 6000, 4096), (4096, 3072));
        assert_eq!(capped_dimensions(6000, 8000, 4096), (3072, 4096));
        assert_eq!(capped_dimensions(8000, 6000, 0), (8000, 6000));
        assert_eq!(capped_dimensions(10000, 10, 4096).0, 4096);
        assert!(capped_dimensions(10000, 10, 4096).1 >= 1);
        assert_eq!(capped_dimensions(4097, 4097, 4096), (4096, 4096));
    }

    #[test]
    fn downscale_box_average_2x2_to_1x1_preserves_alpha_average() {
        // 2x2 -> 1x1: channel means (10+20+30+40)/4=25 etc, alpha 0 => 0.
        let rgba = vec![
            10, 20, 30, 0, //
            20, 20, 30, 0, //
            30, 20, 30, 0, //
            40, 20, 30, 0,
        ];
        let (w, h, out) = downscale_rgba(2, 2, rgba, 1);
        assert_eq!((w, h), (1, 1));
        assert_eq!(out, vec![25, 20, 30, 0]);
    }

    #[test]
    fn downscale_odd_sizes_partition_covers_every_pixel() {
        // 5x3 capped to longest edge 2 -> 2x1 (round(3*2/5)=1).
        // src R = x + y*10. dst0 covers x 0..2 (floor div: 0, 2/2=0? )
        // partition: dx0 x[0,2), dx1 x[2,5); dy0 y[0,3).
        let mut rgba = Vec::new();
        for y in 0..3u8 {
            for x in 0..5u8 {
                rgba.extend_from_slice(&[x + y * 10, 100, 200, 255]);
            }
        }
        let (w, h, out) = downscale_rgba(5, 3, rgba, 2);
        assert_eq!((w, h), (2, 1));
        assert_eq!(out.len(), 2 * 4);
        // dst0: x in {0,1}, y in {0,1,2}: R={0,1,10,11,20,21} mean 63/6=10 (rounded)
        assert_eq!(out[0], 11); // (63+3)/6 = 11
        assert_eq!(out[3], 255);
        // dst1: x in {2,3,4}: R={2,3,4,12,13,14,22,23,24} mean 117/9=13
        assert_eq!(out[4], 13);
        assert_eq!(out[6], 200);
    }

    #[test]
    fn downscale_noop_when_within_cap() {
        let rgba = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let (w, h, out) = downscale_rgba(2, 1, rgba.clone(), 4096);
        assert_eq!((w, h), (2, 1));
        assert_eq!(out, rgba);
    }

    #[test]
    fn decode_capped_reports_original_and_downscaled_flag() {
        let bytes = include_bytes!("../tests/fixtures/tiny.heic");
        let full = decode_heif_capped(bytes, 0).unwrap();
        assert_eq!((full.width, full.height), (64, 48));
        assert_eq!((full.original_width, full.original_height), (64, 48));
        assert!(!full.downscaled && !full.was_downscaled());
        let capped = decode_heif_capped(bytes, 32).unwrap();
        assert_eq!((capped.width, capped.height), (32, 24));
        assert_eq!((capped.original_width, capped.original_height), (64, 48));
        assert!(capped.downscaled && capped.was_downscaled());
        assert_eq!(capped.rgba.len(), 32 * 24 * 4);
        assert!(!capped.has_alpha);
    }

    #[test]
    fn small_caps_use_the_embedded_thumbnail() {
        let bytes = include_bytes!("../../../crates/oc-heif/tests/data/thumbnail.heic");
        let full = decode_heif_capped(bytes, 0).unwrap();
        let small = decode_heif_capped(bytes, 384).unwrap();
        assert_eq!((small.original_width, small.original_height), (full.width, full.height));
        assert!(small.downscaled && small.width.max(small.height) <= 384);
        assert_eq!(small.rgba.len(), (small.width * small.height * 4) as usize);
        // Too large for the thumbnail: made from the photo.
        let (width, height) = capped_dimensions(full.width, full.height, 640);
        let large = decode_heif_capped(bytes, 640).unwrap();
        assert_eq!((large.width, large.height), (width, height));
    }

    #[test]
    fn garbage_is_invalid_not_unsupported() {
        let err = decode_heif(b"nope").unwrap_err();
        assert_eq!(err, DecodeError::Invalid("file is too short to be HEIF".into()));
        assert!(err.to_string().starts_with("HEIC_INVALID:"));
    }

    #[test]
    fn pack_layout_is_v2_big_endian_header_then_rgba() {
        let decoded = DecodedImage {
            gain_map: None,
            width: 2,
            height: 1,
            original_width: 4,
            original_height: 2,
            has_alpha: true,
            downscaled: true,
            rgba: vec![100, 0, 255, 128, 5, 6, 7, 255],
        };
        assert_eq!(
            pack(&decoded),
            vec![
                2, // version
                0, 0, 0, 2, // width
                0, 0, 0, 1, // height
                0, 0, 0, 4, // original width
                0, 0, 0, 2, // original height
                1, // has_alpha
                1, // downscaled
                50, 0, 128, 128, 5, 6, 7, 255,
            ]
        );
    }

    #[test]
    fn decodes_tiny_heic_fixture() {
        let bytes = include_bytes!("../tests/fixtures/tiny.heic");
        let decoded = decode_heif(bytes).expect("tiny.heic fixture must decode");
        assert_eq!((decoded.width, decoded.height), (64, 48));
        assert_eq!((decoded.original_width, decoded.original_height), (64, 48));
        assert!(!decoded.has_alpha);
        assert_eq!(decoded.rgba.len(), 64 * 48 * 4);
        let packed = pack(&decoded);
        assert_eq!(packed.len(), 19 + 64 * 48 * 4);
        assert_eq!(packed[0], 2);
        assert_eq!(&packed[4..5], &[64]);
        assert_eq!(packed[17], 0);
        assert_eq!(packed[18], 0);
    }
}
