//! oc-hevc: a pure-Rust HEVC / H.265 implementation.
//!
//! The crate is organised in layers:
//!   * bitreader  - RBSP bit reader with emulation-prevention removal.
//!   * nal        - NAL unit headers and Annex-B / length delimited framing.
//!   * param      - VPS, SPS, PPS, profile-tier-level and VUI parsing.
//!
//! Everything is dependency free. Safe Rust is the default. `unsafe` code is
//! in three places: the vector types in `simd`, together with its macro that
//! builds a kernel for AVX2 as well; the loads and stores of `mc`, which are
//! checked once for a block; and `frame`, where one thread reads rows that
//! another has finished.

// Other modules must not use `unsafe`, which the compiler checks on every
// target but x86_64, where the macro for AVX2 puts some into the modules that
// use it.
#![cfg_attr(not(target_arch = "x86_64"), deny(unsafe_code))]

pub mod bitreader;
pub mod cabac;
pub mod contexts;
pub mod dct_table;
pub mod deblock;
pub mod decoder;
pub mod error;
mod frame;
pub mod intra;
#[doc(hidden)]
pub mod mc;
#[doc(hidden)]
pub mod simd;
pub mod motion;
pub mod nal;
pub mod param;
pub mod picture;
pub mod residual;
pub mod sao;
pub mod slice;
pub mod slice_header;
pub mod trace;
pub mod transform;

pub use decoder::{Decoder, Flush};
pub use error::{Error, Result};
pub use frame::{DecodedFrame, Stored};

/// HEVC profiles as defined by Annex A of ITU-T H.265.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    Main,
    Main10,
    MainStillPicture,
    Rext,
    Unknown(u8),
}

impl Profile {
    pub fn from_idc(idc: u8) -> Profile {
        match idc {
            1 => Profile::Main,
            2 => Profile::Main10,
            3 => Profile::MainStillPicture,
            4 => Profile::Rext,
            other => Profile::Unknown(other),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Profile::Main => "Main",
            Profile::Main10 => "Main 10",
            Profile::MainStillPicture => "Main Still Picture",
            Profile::Rext => "Range Extensions",
            Profile::Unknown(_) => "Unknown",
        }
    }
}
