//! oc-avc: a dependency-free H.264/AVC bitstream parser and decoder.
//!
//! This is an independent implementation written from the normative
//! H.264 specification (ITU-T Rec. H.264). FFmpeg/libx264 are used only
//! as black-box oracles for bit-exactness testing - never as a source
//! to copy from. See the "Hard rules" section in the repository README.
//!
//! Current state: SPS/PPS/slice-header parsing, POC (types 0 and 2)
//! and reference picture list construction are in place; macroblock
//! reconstruction is added in stages and anything not yet implemented
//! is rejected with a named `Unsupported` error.

pub mod bitreader;
pub mod deblock;
pub mod decoder;
pub mod error;
pub mod mb;
pub mod mbinfo;
pub mod nal;
pub mod param;
pub mod picture;
pub mod predict;
pub mod residual;
pub mod tables;

pub use decoder::Decoder;
pub use error::{Error, Result};
pub use picture::Picture;
