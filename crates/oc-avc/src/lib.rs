//! oc-avc: a dependency-free H.264/AVC decoder.
//!
//! This is an independent implementation written from the normative
//! H.264 specification (ITU-T Rec. H.264). FFmpeg/libx264 are used only
//! as black-box oracles for bit-exactness testing - never as a source
//! to copy from. See the "Hard rules" section in the repository README.
//!
//! Scope: progressive (frame) pictures, 8-bit 4:2:0 and 4:0:0, CAVLC
//! and CABAC, I/P/B slices with every macroblock and sub-macroblock
//! type, Intra 4x4 / 8x8 / 16x16 and I_PCM, the 8x8 transform, custom
//! scaling matrices, spatial and temporal direct prediction, explicit
//! and implicit weighted prediction, long-term references and
//! reference list modification, POC types 0/1/2, multiple slices, and
//! the deblocking filter (Baseline, Main and progressive High
//! profiles). Interlaced coding (field pictures / MBAFF), FMO/ASO
//! slice groups, SP/SI slices, data partitioning, 4:2:2/4:4:4,
//! bit depths above 8 and lossless transform bypass are rejected with
//! named `Unsupported` errors; nothing unimplemented is silently
//! misdecoded.

pub mod bitreader;
pub mod cabac;
pub mod deblock;
pub mod decoder;
pub mod error;
pub mod inter;
pub mod intra;
pub mod mbinfo;
pub mod nal;
pub mod param;
pub mod picture;
pub mod slice;
pub mod spec_tables;
pub mod transform;
pub mod vlc;

pub use decoder::Decoder;
pub use error::{Error, Result};
pub use picture::Picture;
