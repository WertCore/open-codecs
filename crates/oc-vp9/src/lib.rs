//! oc-vp9: a dependency-free VP9 bitstream parser and decoder.
//!
//! This is an independent implementation written from the normative VP9
//! specification (draft v0.7). FFmpeg/libvpx are used only as black-box
//! oracles for bit-exactness and performance testing — never as a source
//! to copy from. See the "Hard rules" section in the repository README.
//!
//! Current state: the f(n) bit reader, the section 9.2 boolean decoder,
//! and the full uncompressed-header parser (section 6.2). Compressed
//! header probability updates and tile reconstruction follow next;
//! features that are parsed ahead of reconstruction are reported as its
//! own state, never silently misdecoded.

pub mod bitreader;
pub mod error;
pub mod header;

pub use error::{Error, Result};
pub use header::{
    parse_frame_header, FrameHeader, FrameType, HeaderState, Segmentation,
};
