//! oc-avc: a dependency-free H.264/AVC bitstream parser and decoder.
//!
//! This is an independent implementation written from the normative
//! H.264 specification (ITU-T Rec. H.264). FFmpeg/libx264 are used only
//! as black-box oracles for bit-exactness testing - never as a source
//! to copy from. See the "Hard rules" section in the repository README.
//!
//! Current state: SPS/PPS/slice-header parsing, POC (types 0 and 2),
//! DPB management and reference list construction, CAVLC Intra16 and
//! intra NxN prediction, intra and inter residuals, P-skip and B-slice
//! reconstruction (direct spatial/temporal, default/implicit/explicit
//! weighted prediction), and deblocking are in place and bit-exact
//! against FFmpeg on the accepted subset (`tests/avc.ps1`). CABAC, 8x8
//! transform, interlaced, FMO, SP/SI and poc-type-1 are rejected with
//! named `Unsupported` errors; nothing unimplemented is ever silently
//! misdecoded.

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
