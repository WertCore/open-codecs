//! Coefficient decoding entry point.
//!
//! Frame and slice headers are parsed and validated (see
//! [`crate::header`]). Reconstructing samples additionally needs the
//! DC/AC coefficient VLC tables, the per-profile quantiser scaling
//! and the integer FDCT/IDCT pair from the Apple ProRes
//! specification; that stage is not implemented yet, so every
//! well-formed frame is rejected here by name rather than being
//! misdecoded. Frames without embedded quantisation matrices are
//! rejected first, also by name.

use crate::error::{Error, Result};
use crate::header::{parse_frame, FrameHeader};

/// A decoded ProRes picture (not yet produced — see module docs).
#[derive(Clone, Debug)]
pub struct DecodedFrame {
    pub header: FrameHeader,
    /// Planar 16-bit samples in Y, Cb, Cr (, alpha when present)
    /// order, once coefficient decoding lands.
    pub planes: Vec<Vec<u16>>,
}

/// Parse one frame and attempt to decode it.
///
/// Header-level problems (truncation, bad tags, unsupported chroma
/// or bit depth, slice-table inconsistencies) are reported by
/// [`parse_frame`]. Well-formed frames then fail with a named
/// unsupported-feature error until coefficient decoding exists.
pub fn decode_frame(data: &[u8]) -> Result<DecodedFrame> {
    let header = parse_frame(data)?;
    if !header.has_matrices() {
        return Err(Error::Unsupported(
            "quantization matrices are not embedded in the frame header \
             (headerSize=20); profile-default matrices are not supported"
                .to_string(),
        ));
    }
    Err(Error::Unsupported(
        "coefficient decoding is not yet implemented (ProRes DC/AC VLC, \
         dequantisation and IDCT are pending)"
            .to_string(),
    ))
}
