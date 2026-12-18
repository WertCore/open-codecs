//! Android JNI bridge for `oc-heif`.
//!
//! The platform-independent core ([`decode_heif`]) turns HEIF/HEIC
//! bytes into packed 8-bit RGBA plus dimensions and an alpha flag, and
//! is exercised by host `cargo test` without any Android SDK.  The JNI
//! entry points in [`jni`] are a thin hand-rolled glue layer (zero
//! external crates) that packs the core result behind a 9-byte header
//! for Kotlin:
//!
//! ```text
//! offset 0..4   width  (big-endian u32)
//! offset 4..8   height (big-endian u32)
//! offset 8      has_alpha (0 = opaque-filled, 1 = decoded alpha)
//! offset 9..    width * height * 4 RGBA bytes, row-major
//! ```
//!
//! Errors are thrown as `java.lang.IllegalArgumentException` whose
//! message starts with a named kind, e.g.
//! `HEIC_UNSUPPORTED[brotli]: unci brotli compression is not supported`,
//! so the viewer can show exactly which HEIF tail was rejected instead
//! of a generic failure.  Orientation (`irot`/`imir`/`clap`) is already
//! applied by `oc-heif`; Kotlin must not apply EXIF rotation again.

pub mod jni;

/// A decoded still image ready to hand to Kotlin/Android `Bitmap`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    /// `true` when a decoded auxiliary alpha channel was present.
    pub has_alpha: bool,
    /// `width * height * 4` bytes in RGBA order.
    pub rgba: Vec<u8>,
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
    } else if lower.contains("msf1") || lower.contains("sequence") {
        "msf1-sequence"
    } else if lower.contains("icc") {
        "icc"
    } else if lower.contains("unsupported") || lower.contains("not supported") {
        "unsupported-feature"
    } else {
        "invalid"
    }
}

/// Decode HEIF/HEIC bytes to packed RGBA.  This is the whole surface
/// the Kotlin side needs; rotation/mirroring/clean-aperture are
/// applied by `oc-heif` exactly as in the desktop `ocheic` tool.
pub fn decode_heif(bytes: &[u8]) -> Result<DecodedImage, DecodeError> {
    let image = oc_heif::decode_rgba(bytes).map_err(|e| {
        let message = e.0;
        let kind = classify(&message);
        if kind == "invalid" {
            DecodeError::Invalid(message)
        } else {
            DecodeError::Unsupported { kind, message }
        }
    })?;
    Ok(DecodedImage {
        width: image.width as u32,
        height: image.height as u32,
        has_alpha: image.has_alpha,
        rgba: image.rgba,
    })
}

/// Pack a decoded image for the JNI boundary: 9-byte header
/// (width BE, height BE, has_alpha byte) followed by the RGBA plane.
pub fn pack(decoded: &DecodedImage) -> Vec<u8> {
    let mut out = Vec::with_capacity(9 + decoded.rgba.len());
    out.extend_from_slice(&decoded.width.to_be_bytes());
    out.extend_from_slice(&decoded.height.to_be_bytes());
    out.push(u8::from(decoded.has_alpha));
    out.extend_from_slice(&decoded.rgba);
    out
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
    }

    #[test]
    fn garbage_is_invalid_not_unsupported() {
        let err = decode_heif(b"nope").unwrap_err();
        assert_eq!(err, DecodeError::Invalid("file is too short to be HEIF".into()));
        assert!(err.to_string().starts_with("HEIC_INVALID:"));
    }

    #[test]
    fn pack_layout_is_big_endian_header_then_rgba() {
        let decoded = DecodedImage {
            width: 2,
            height: 1,
            has_alpha: true,
            rgba: vec![1, 2, 3, 4, 5, 6, 7, 8],
        };
        assert_eq!(
            pack(&decoded),
            vec![0, 0, 0, 2, 0, 0, 0, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8]
        );
    }

    #[test]
    fn decodes_tiny_heic_fixture() {
        let bytes = include_bytes!("../tests/fixtures/tiny.heic");
        let decoded = decode_heif(bytes).expect("tiny.heic fixture must decode");
        assert_eq!((decoded.width, decoded.height), (64, 48));
        assert!(!decoded.has_alpha);
        assert_eq!(decoded.rgba.len(), 64 * 48 * 4);
        let packed = pack(&decoded);
        assert_eq!(packed.len(), 9 + 64 * 48 * 4);
        assert_eq!(&packed[3..4], &[64]);
        assert_eq!(packed[8], 0);
    }
}
