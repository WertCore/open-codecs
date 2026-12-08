//! oc-vp9: a dependency-free VP9 bitstream parser and decoder.
//!
//! This is an independent implementation written from the normative VP9
//! specification (draft v0.7). FFmpeg/libvpx are used only as black-box
//! oracles for bit-exactness and performance testing — never as a source
//! to copy from. See the "Hard rules" section in the repository README.
//!
//! Current state: the f(n) bit reader, the section 9.2 boolean decoder,
//! the full uncompressed-header parser (section 6.2), generated default
//! probability tables (sections 6.3.5/10.5), and the intra compressed
//! header (section 6.3: tx mode and probability updates, validated by the
//! boolean decoder's exit padding). Tile decoding and inter probability
//! updates follow next; features that are parsed ahead of reconstruction
//! are reported as their own state, never silently misdecoded.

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
