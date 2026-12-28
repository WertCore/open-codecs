//! oc-avc: a dependency-free H.264/AVC bitstream parser and decoder.
//!
//! This is an independent implementation written from the normative
//! H.264 specification (ITU-T Rec. H.264). FFmpeg/libx264 are used only
//! as black-box oracles for bit-exactness testing - never as a source
//! to copy from. See the "Hard rules" section in the repository README.
//!
//! Current state: SPS/PPS/slice-header parsing, POC (types 0 and 2),
//! DPB management and reference list construction, CAVLC Intra16
//! prediction-only and P-skip reconstruction, and deblocking are in
//! place and bit-exact against FFmpeg on the accepted subset
//! (`tests/avc.ps1`). CABAC, B slices, intra NxN, Intra16/chroma DC
//! residuals and non-skip P residuals are rejected with named
//! `Unsupported` errors pending tz/run/DC table calibration; nothing
//! unimplemented is ever silently misdecoded.

pub mod bitreader;
pub mod cabac;
pub mod deblock;
pub mod decoder;
pub mod error;
pub mod intra;
pub mod mb;
pub mod mbinfo;
pub mod nal;
pub mod param;
pub mod picture;
pub mod predict;
pub mod residual;
pub mod spec_tables;
pub mod tables;
pub mod transform;
pub mod vlc;

pub use decoder::Decoder;
pub use error::{Error, Result};
pub use picture::Picture;
