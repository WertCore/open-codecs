//! Bit-level building blocks shared by the codec and container crates.
//!
//! What belongs here is mechanism that at least two crates need with exactly
//! the same behaviour: how bytes are framed into NAL units, how bits are
//! read and written. What a syntax element means (NAL unit types, parameter
//! sets, code tables) stays in the codec that owns it.
//!
//! The crate depends on nothing, and every codec crate depends on this one
//! rather than on another codec, so linking one codec never links a second.

#![forbid(unsafe_code)]

pub mod nal;
pub mod rbsp;
mod reader;
mod writer;

pub use reader::{BitReader, Error, Result};
pub use writer::BitWriter;
