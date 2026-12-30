//! Errors returned by the VVC parser/decoder.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    UnexpectedEof,
    InvalidUe,
    InvalidNalType(u8),
    InvalidNalHeader(&'static str),
    InvalidParameterSet(&'static str),
    Unsupported(&'static str),
    Decode(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::UnexpectedEof => write!(f, "unexpected end of bitstream"),
            Error::InvalidUe => write!(f, "invalid exp-golomb code"),
            Error::InvalidNalType(t) => write!(f, "invalid NAL unit type {}", t),
            Error::InvalidNalHeader(m) => write!(f, "invalid NAL unit header: {}", m),
            Error::InvalidParameterSet(m) => write!(f, "invalid parameter set: {}", m),
            Error::Unsupported(m) => write!(f, "unsupported feature: {}", m),
            Error::Decode(m) => write!(f, "decode error: {}", m),
        }
    }
}

impl std::error::Error for Error {}

impl From<oc_bitstream::Error> for Error {
    fn from(error: oc_bitstream::Error) -> Error {
        match error {
            oc_bitstream::Error::UnexpectedEof => Error::UnexpectedEof,
            oc_bitstream::Error::InvalidUe => Error::InvalidUe,
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;
