//! oc-vp8: a dependency-free VP8 bitstream parser and decoder.
//!
//! This is an independent implementation written from the normative
//! VP8 specification (RFC 6386). FFmpeg/libvpx are used only as
//! black-box oracles for bit-exactness testing - never as a source to
//! copy from. See the "Hard rules" section in the repository README.
//!
//! This initial stage provides the boolean arithmetic decoder
//! (RFC 6386 section 9.2) and the LSB-first reader for the
//! uncompressed frame header.

//! This stage adds the probability state and the RFC 6386 constant
//! tables (token trees, zig-zag order, quantiser steps).

pub mod bitreader;
pub mod booldec;
pub mod error;
pub mod header;
pub mod loopfilter;
pub mod predict;
pub mod probs;
pub mod tables;
pub mod transform;

pub use header::{parse_compressed_header, FrameHeader, FrameType, HeaderState};

pub use error::{Error, Result};
