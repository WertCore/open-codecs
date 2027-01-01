//! oc-dts: a DTS Coherent Acoustics and DTS-HD decoder.
//!
//! Written from ETSI TS 102 114 V1.6.1. The modules follow its clauses:
//!
//! * [`header`] - the core frame header and the stored forms (5.4);
//! * `subband`, `core` - subband coding and the core substream (5);
//! * `extension` - XCH, XXCH, X96 and XBR (6);
//! * [`substream`] - extension substreams and audio assets (7);
//! * `xll` - the lossless extension of DTS-HD Master Audio (8);
//! * `synthesis` - the filter banks (C.3.6, C.3.7);
//! * `output` - dynamic range, dialogue level and stereo from more channels;
//! * `presentation` - several audio assets, one of them or a mix (7.3, C.5 to C.7);
//! * [`stream`] - access units in raw streams and `.dtshd` files.

mod bands;
mod core;
mod crc;
mod decoder;
mod extension;
pub mod header;
mod huffman;
mod layout;
mod lossless;
mod measured;
mod output;
mod presentation;
mod smoothing;
pub mod stream;
mod subband;
pub mod substream;
mod synthesis;
mod tables;
mod xll;

pub use decoder::{Decoder, Downmix, Frame, Options, Profile, Samples};
pub use presentation::Contents;

use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The stream breaks a rule of the standard, or ends early.
    Malformed(&'static str),
    /// The stream uses a feature this decoder does not implement.
    Unsupported(&'static str),
    /// No DTS frame could be found at all.
    NoFrames,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Malformed(what) => write!(f, "malformed DTS stream: {what}"),
            Error::Unsupported(what) => write!(f, "unsupported DTS feature: {what}"),
            Error::NoFrames => write!(f, "no DTS frames found"),
        }
    }
}

impl std::error::Error for Error {}

impl From<oc_bitstream::Error> for Error {
    fn from(_: oc_bitstream::Error) -> Self {
        Error::Malformed("frame ends early")
    }
}

/// Target layout of a downmix (Table 5-32).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DownmixKind {
    Mono,
    LoRo,
    LtRt,
    ThreeFront,
    TwoFrontOneRear,
    TwoFrontTwoRear,
    ThreeFrontOneRear,
}

impl DownmixKind {
    fn from_code(code: u32) -> Option<Self> {
        Some(match code {
            0 => DownmixKind::Mono,
            1 => DownmixKind::LoRo,
            2 => DownmixKind::LtRt,
            3 => DownmixKind::ThreeFront,
            4 => DownmixKind::TwoFrontOneRear,
            5 => DownmixKind::TwoFrontTwoRear,
            6 => DownmixKind::ThreeFrontOneRear,
            _ => return None,
        })
    }

    pub fn outputs(self) -> usize {
        match self {
            DownmixKind::Mono => 1,
            DownmixKind::LoRo | DownmixKind::LtRt => 2,
            DownmixKind::ThreeFront | DownmixKind::TwoFrontOneRear => 3,
            DownmixKind::TwoFrontTwoRear | DownmixKind::ThreeFrontOneRear => 4,
        }
    }
}

/// Downmix coefficients carried in the stream: for each output, one per coded
/// channel in stream order with the LFE channel last, scaled by 2^15.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Coefficients {
    pub kind: DownmixKind,
    pub coefficients: Vec<i32>,
}

/// Turns a 9-bit downmix code into a coefficient scaled by 2^15 (C.9).
fn downmix_coefficient(code: u32) -> Option<i32> {
    let index = (code & 0xff) as usize;
    let magnitude = match index {
        0 => 0,
        _ => *tables::DOWNMIX.get(index - 1)? as i32,
    };
    Some(if code & 0x100 != 0 {
        magnitude
    } else {
        -magnitude
    })
}
