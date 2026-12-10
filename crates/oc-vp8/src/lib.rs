//! oc-vp8: a dependency-free VP8 bitstream parser and decoder.
//!
//! This is an independent implementation written from the normative
//! VP8 specification (RFC 6386). FFmpeg/libvpx are used only as
//! black-box oracles for bit-exactness testing - never as a source to
//! copy from. See the "Hard rules" section in the repository README.
//!
//! Scope: uncompressed and compressed headers, boolean arithmetic
//! decoding (constant probabilities, header updates only), DCT/WHT
//! inverse transforms, 16x16/8x8/4x4 intra prediction, inter
//! prediction (last/golden/altref references, census-based MV
//! prediction, split subblocks), segmentation, in-loop filtering,
//! and multi-partition token streams. Verified bit-exact against
//! libvpx-vp8 oracle streams by tests/vp8.ps1.

pub mod bitreader;
pub mod booldec;
pub mod decode;
pub mod error;
pub mod header;
pub mod loopfilter;
pub mod predict;
pub mod probs;
pub mod spec_tables;
pub mod tables;
pub mod transform;

pub use decode::{Decoded, DecoderState};
pub use error::{Error, Result};
pub use header::{parse_compressed_header, FrameHeader, FrameType, HeaderState};
