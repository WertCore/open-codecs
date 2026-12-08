//! Error type shared by the VP9 parser and decoder.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Ran past the end of the available bytes.
    UnexpectedEof,
    /// The bitstream violates a conformance rule.
    Invalid(&'static str),
    /// A feature that is parsed but not yet reconstructed.
    Unsupported(&'static str),
    /// A detailed, dynamically formatted parse error.
    Decode(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::UnexpectedEof => write!(f, "unexpected end of VP9 bitstream"),
            Error::Invalid(m) => write!(f, "invalid VP9 bitstream: {m}"),
            Error::Unsupported(m) => write!(f, "unsupported VP9 feature: {m}"),
            Error::Decode(m) => write!(f, "VP9 decode error: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
