//! Errors the decoder returns.

use std::fmt;

/// Why a frame could not be decoded.
///
/// Every process or feature outside the scope of this decoder has its own
/// [`Error::Unsupported`] entry, so a caller always learns by name what the
/// stream uses; nothing is guessed at or decoded approximately.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// There is no start of image marker: the data is not a JPEG frame.
    NotJpeg,
    /// A JPEG process or feature this decoder does not implement, named.
    Unsupported(&'static str),
    /// The data ends before the segment, table or scan it announces.
    Truncated(&'static str),
    /// Data that does not follow ITU-T T.81.
    Malformed(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotJpeg => write!(f, "not a JPEG frame"),
            Error::Unsupported(what) => write!(f, "unsupported JPEG feature: {what}"),
            Error::Truncated(what) => write!(f, "truncated {what}"),
            Error::Malformed(what) => write!(f, "malformed JPEG: {what}"),
        }
    }
}

impl std::error::Error for Error {}

/// The result of decoding: a value, or why there is none.
pub type Result<T> = std::result::Result<T, Error>;
