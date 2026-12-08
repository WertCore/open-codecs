//! oc-vp9: a dependency-free VP9 bitstream parser and decoder.
//!
//! This is an independent implementation written from the normative VP9
//! specification (draft v0.7). FFmpeg/libvpx are used only as black-box
//! oracles for bit-exactness and performance testing — never as a source
//! to copy from. See the "Hard rules" section in the repository README.
//!
//! Current state: complete intra and inter decoding (profiles 0–3,
//! 8/10/12-bit, tiles, segmentation, superframes, probability-context
//! adaptation), bit-exact against FFmpeg/libvpx across the test corpus
//! and wired into the `oc-codecs` registry. Segmentation header and
//! feature paths are validated on spliced conforming streams (FFmpeg
//! decodes them identically); segment-id tree reads under
//! `update_map=1` remain the only branch without oracle evidence,
//! because libvpx would not emit such streams through FFmpeg.

pub mod bitreader;
pub mod compressed;
pub mod decode;
pub mod error;
pub mod header;
pub mod loopfilter;
pub mod predict;
pub mod probs;
pub mod probs2;
pub mod tables;
pub mod tile;
pub mod transform;

pub use compressed::{parse_compressed_header_intra, CompressedHeader, FrameProbs};
pub use decode::{Decoded, DecoderState};
pub use error::{Error, Result};
pub use header::{
    parse_frame_header, FrameHeader, FrameType, HeaderState, Segmentation,
};
