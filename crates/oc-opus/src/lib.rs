//! `oc-opus`: a dependency-free decoder for Opus (RFC 6716 with the updates of
//! RFC 8251), and for what containers say about it (RFC 7845, RFC 8486).

#[macro_use]
mod cpu;
mod celt;
mod comments;
mod decoder;
mod head;
mod math;
mod packet;
mod range;
mod silk;
mod stream;
mod ts;

use std::fmt;

pub use comments::Loudness;
pub use decoder::Decoder;
pub use head::{is_head, Head};
pub use packet::{samples, Bandwidth, Mode, Packet, Toc, MOST_SAMPLES};
pub use stream::StreamDecoder;
pub use ts::AccessUnit;

/// The most samples of an Opus frame: 60 ms.
const MOST_FRAME: usize = 2880;
/// The samples of one frame, in up to two channels.
type Planes = [[f32; MOST_FRAME]; 2];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// A rule of the specification is broken.
    Malformed(&'static str),
    /// A feature that this decoder does not have.
    Unsupported(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Malformed(what) => write!(f, "malformed Opus: {what}"),
            Error::Unsupported(what) => write!(f, "unsupported Opus: {what}"),
        }
    }
}

impl std::error::Error for Error {}
