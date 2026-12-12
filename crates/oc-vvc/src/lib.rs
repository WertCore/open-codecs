//! oc-vvc: a pure-Rust VVC / H.266 bitstream parser.
//!
//! Implemented so far (H.266 syntax, 7.3):
//!   * `bitreader` - RBSP bit reader with emulation-prevention removal.
//!   * `nal`       - two-byte NAL unit headers (7.3.1.2) and Annex-B /
//!                   length-delimited framing.
//!   * `param`     - VPS, SPS and PPS prefixes (7.3.2.2-7.3.2.4) and the
//!                   general profile/tier/level syntax.
//!   * `picture`   - picture header (7.3.2.5) prefix.
//!   * `slice`     - slice header (7.3.3) prefix.
//!   * `decoder`   - NAL dispatch over the above. VCL (slice data) NALs
//!                   are rejected with a named `Error::Unsupported`
//!                   until CABAC slice decoding lands; nothing is
//!                   silently mis-decoded.
//!
//! Everything is dependency free and safe Rust.

#![forbid(unsafe_code)]

pub mod bitreader;
pub mod cabac;
pub mod decoder;
pub mod error;
pub mod nal;
pub mod param;
pub mod picture;
pub mod slice;
pub mod slice_data;
pub mod spec_tables;

pub use decoder::{Decoder, Picture};

pub use error::{Error, Result};
