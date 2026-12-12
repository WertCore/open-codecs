//! Error type shared by the ProRes parser and (future) decoder.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Ran past the end of the available bytes.
    UnexpectedEof,
    /// The bitstream violates a conformance rule.
    Invalid(&'static str),
    /// A detailed, dynamically formatted parse error.
    Decode(String),
    /// A feature that is parsed but not yet reconstructed.
    Unsupported(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::UnexpectedEof => write!(f, "unexpected end of ProRes frame"),
            Error::Invalid(m) => write!(f, "invalid ProRes frame: {m}"),
            Error::Decode(m) => write!(f, "ProRes parse error: {m}"),
            Error::Unsupported(m) => write!(f, "unsupported ProRes feature: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
