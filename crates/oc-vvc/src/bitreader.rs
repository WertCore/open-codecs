//! RBSP bit reading for VVC parameter sets and headers (H.266 7.1/7.3).
//!
//! VVC uses the same emulation prevention and the same `u(n)`, `ue(v)` and
//! `se(v)` descriptors as H.264 and H.265, so all of it is shared.

pub use oc_bitstream::rbsp::{ebsp_to_rbsp, rbsp_to_ebsp};
pub use oc_bitstream::BitReader;
