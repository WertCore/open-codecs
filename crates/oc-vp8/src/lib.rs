//! oc-vp8: a dependency-free VP8 bitstream parser and decoder.
//!
//! This is an independent implementation written from the normative
//! VP8 specification (RFC 6386). FFmpeg/libvpx are used only as
//! black-box oracles for bit-exactness testing - never as a source to
//! copy from. See the "Hard rules" section in the repository README.
//!
//! Scope: uncompressed and compressed headers, boolean arithmetic
//! decoding with probability adaptation, DCT/WHT inverse transforms,
//! 16x16/8x8/4x4 intra prediction, inter prediction (last/golden/
//! altref references, near/far/new MVs, split subblocks), CDB
//! segmentation, in-loop filtering, and multi-partition token streams.
//!
//! Known limitation: the token-probability table entries and a few
//! quantiser scalings are implemented from the RFC 6386 structure and
//! still require entry-by-entry verification against the spec tables;
//! pixel output is therefore not yet bit-exact against libvpx streams
//! (see tests/vp8.ps1, which reports the measured mismatch).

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
