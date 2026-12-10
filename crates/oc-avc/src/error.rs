//! Error type shared by the H.264 parser and decoder.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    UnexpectedEof,
    InvalidUe,
    Invalid(&'static str),
    InvalidParameterSet(&'static str),
    /// A feature that is parsed (or recognised) but not reconstructed.
    /// Named explicitly so callers never silently misdecode a stream the
    /// decoder does not yet implement.
    Unsupported(&'static str),
    Decode(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::UnexpectedEof => write!(f, "unexpected end of H.264 bitstream"),
            Error::InvalidUe => write!(f, "invalid exp-golomb code"),
            Error::Invalid(m) => write!(f, "invalid H.264 bitstream: {m}"),
            Error::InvalidParameterSet(m) => write!(f, "invalid parameter set: {m}"),
            Error::Unsupported(m) => write!(f, "unsupported H.264 feature: {m}"),
            Error::Decode(m) => write!(f, "H.264 decode error: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
