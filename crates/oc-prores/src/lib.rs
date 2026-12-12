//! oc-prores: a dependency-free Apple ProRes frame parser and
//! coefficient decoder, written from the Apple ProRes frame
//! format. FFmpeg's `prores_ks` encoder is used only as a
//! black-box oracle for testing — never as a source to copy
//! from. See the "Hard rules" section in the repository README.
//!
//! Scope: complete, validated parsing of the frame header
//! (dimensions, chroma format, interlace flag, aspect ratio,
//! colour description, alpha channel type, the version word at
//! bytes 10–11 and byte 27 whose low two bits select embedded
//! vs profile-default quantisation matrices, and the embedded
//! quantisation matrices when present) and of the slice-size
//! table (including the slice-resolution byte), plus DC/AC
//! coefficient reconstruction for the Proxy / LT / Standard /
//! HQ (4:2:2) and 4444 / 4444XQ (4:4:4, without alpha) layouts:
//! signed Exp-Golomb DC prediction, prev-coefficient-indexed AC
//! level tables with Exp-Golomb runs (order selected by the
//! previous run length), dequantisation by
//! the slice quantiser and the embedded matrices, and inverse
//! DCT reconstruction. Vertical details (DC diff orders by
//! previous-diff magnitude, DCabs order from the slice header
//! byte, matrix selection by byte 27, slice tiling by the
//! resolution byte) were resolved by black-box oracle probing;
//! see [`decode`] for the exact rules used.
//!
//! Known remaining gaps: alpha planes, profile-default
//! quantisation matrices (`headerSize=20`, byte 27 selecting
//! defaults), slice resolutions other than height 1 with width
//! 1/2/4/8 macroblocks, interlaced frames and frame versions
//! > 1 are rejected by name. Truncated or over-long segments
//! are hard errors (no silent zero-fill). Dense content is not
//! yet bit-exact: the separable integer IDCT here is a direct
//! fixed-point form fitted to single-coefficient oracle
//! patterns (99%+ exact there, residual +-1 on boundary
//! pixels), and rare run codings in high scans of dense slices
//! still desynchronise reconstruction (such frames now fail
//! with a named truncation/excess error instead of silently
//! misdecoding) — see the PR description for measured numbers.
//!
//! Planned sample output (produced by [`decode_frame`]): raw
//! planar little-endian `u16` planes in Y, Cb, Cr order holding
//! 10-bit samples in the low bits, exactly the layout FFmpeg
//! writes for `yuv422p10le` / `yuv444p10le` rawvideo. Chroma
//! planes are `(width+1)/2 x height` for 4:2:2 and
//! `width x height` for 4:4:4.
//!
//! No `oc-media` registry adapter is registered yet: the neutral
//! [`oc_media::Frame`] carries only Y/U/V planes, so 4444 alpha
//! would be lost through the registry. The CLI
//! (`ocproresdecode`) drives this crate directly until the
//! neutral frame gains an alpha plane.

pub mod decode;
pub mod error;
pub mod header;

pub use decode::decode_frame;
pub use error::{Error, Result};
pub use header::{parse_frame, Chroma, FrameHeader, SliceInfo};
