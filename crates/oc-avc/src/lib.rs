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
//!
//! Safe Rust is the default. `unsafe` code is confined to three places. One
//! is the SIMD kernels, NEON on aarch64 and SSE2 on x86_64, which are
//! baseline features of these targets, and AVX2 where the CPU has it: each
//! kernel's caller checks the memory it may touch, and unit tests require
//! every kernel to match its scalar reference. Functions that are compiled a
//! second time for AVX2 are called through the same check of the CPU. The
//! second is a CABAC bin on x86_64, whose conditional moves are written out.
//! The third is [`shared`], where a frame is split between the thread that
//! decodes it and those that predict from its finished rows.

#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub mod avx2;
pub mod bitreader;
pub mod cabac;
pub mod deblock;
pub mod decoder;
pub mod error;
mod frame;
pub mod inter;
pub mod intra;
pub mod mbinfo;
mod mvpred;
pub mod nal;
pub mod param;
pub mod picture;
mod recon;
mod residual;
pub mod shared;
pub mod slice;
pub mod spec_tables;
pub mod transform;
mod versions;
pub mod vlc;

pub use decoder::Decoder;
pub use error::{Error, Result};
pub use picture::Picture;
