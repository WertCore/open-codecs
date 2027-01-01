//! oc-flac: a pure-Rust FLAC decoder, written from RFC 9639.
//!
//! Frames in a container, each in a packet:
//!
//! ```no_run
//! # fn main() -> Result<(), oc_flac::Error> {
//! # let (private, packets): (Vec<u8>, Vec<Vec<u8>>) = Default::default();
//! let config = oc_flac::Config::parse(&private)?;
//! let mut decoder = oc_flac::Decoder::new(Some(config.info));
//! let mut samples: Vec<i32> = Vec::new();
//! for packet in &packets {
//!     decoder.decode(packet, &mut samples)?;
//! }
//! # Ok(())
//! # }
//! ```
//!
//! A FLAC file:
//!
//! ```no_run
//! # fn main() -> std::io::Result<()> {
//! let file = std::fs::File::open("sound.flac")?;
//! let mut reader = oc_flac::Reader::open(file)?.expect("a FLAC file");
//! let mut samples: Vec<i32> = Vec::new();
//! while let Some(item) = reader.next(&mut samples)? {
//!     if let oc_flac::Item::Frame(frame) = item {
//!         println!("{} samples at {}", frame.header.block_size, frame.sample);
//!     }
//!     samples.clear();
//! }
//! # Ok(())
//! # }
//! ```
//!
//! * `metadata` - STREAMINFO and the other blocks before the sound;
//! * `frame` - frame headers;
//! * `bits` - the bit reader with the Rice code;
//! * `predict` - the predictors;
//! * `decoder` - frames to samples;
//! * `reader` - finds the frames of a file, also of a damaged one, and seeks;
//! * `crc`, `md5` - checksums.

mod bits;
mod crc;
mod decoder;
mod frame;
mod md5;
pub mod metadata;
mod predict;
mod reader;

use std::fmt;

pub use decoder::Decoder;
pub use frame::{FrameHeader, Stereo};
pub use md5::Md5;
pub use metadata::{Config, StreamInfo};
pub use reader::{Frame, Item, Reader};

pub const MAX_CHANNELS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// More data is needed.
    EndsEarly,
    /// The data contradicts itself or the specification.
    Malformed(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::EndsEarly => write!(f, "malformed stream: the data ends early"),
            Error::Malformed(what) => write!(f, "malformed stream: {what}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// Whether the CPU has what the x86_64 code is written for.
#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("bmi1")
        && is_x86_feature_detected!("bmi2")
        && is_x86_feature_detected!("lzcnt")
}
