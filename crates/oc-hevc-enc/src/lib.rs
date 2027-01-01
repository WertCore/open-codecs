//! HEVC (H.265) encoders for 4:2:0 video with 8 or 10 bits.
//!
//! * [`Encoder`] has all tools: coding blocks from 64 to 8 samples and every
//!   division of them, several reference pictures, B pictures in layers, explicit
//!   weights, and control of the rate. Its presets go from quick to thorough.
//! * [`VideoEncoder`] is for speed above all: one picture in, one out, without
//!   delay.
//! * [`SpliceEncoder`] makes pictures for a place in the stream of another encoder,
//!   without loss if need be.
//!
//! All of them keep the pictures that a decoder makes of their streams, and give
//! the same stream for any number of threads and on every CPU.

mod cabac;
mod full;
mod kernels;
mod mp4;
mod progress;
mod splice;
mod video;

pub use full::{Buffer, Encoder, EncoderConfig, Packet, Preset, RateControl, Statistic};
pub use mp4::mp4;
pub use splice::{Place, Samples, SpliceEncoder};
pub use video::{EncodedFrame, VideoConfig, VideoEncoder};

/// Errors the encoder can return before any bits are written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A width or height that the encoder does not take; it is said where the size
    /// is set which ones it does.
    InvalidSize,
    /// QP outside 0..=51.
    InvalidQp,
    /// Input buffer shorter than one 4:2:0 frame.
    InputTooShort,
    /// Neither 8 nor 10 bits, or a picture with the other number of them, or a
    /// stream with samples or tools that are not supported.
    InvalidDepth,
    /// A rate of pictures or bits, or a buffer, that is zero, out of range or does
    /// not fit to the others.
    InvalidRate,
    /// Another option, by its name.
    InvalidOption(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InvalidSize => write!(f, "pictures of this size are not supported: 4:2:0 needs even sides, of at most 8192"),
            Error::InvalidQp => write!(f, "qp must be in 0..=51"),
            Error::InputTooShort => write!(f, "input does not hold a full frame"),
            Error::InvalidOption(name) => write!(f, "{name} is out of range"),
            Error::InvalidRate => write!(f, "the rate of pictures or bits or the buffer is out of range"),
            Error::InvalidDepth => write!(f, "bit depth is not that of the encoder, or not 8 or 10"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
