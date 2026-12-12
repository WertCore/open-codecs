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
//! byte, matrix selection by byte 27, slice tiling with greedy
//! power-of-two slice widths per row, profile-dependent IDCT
//! output saturation) were resolved by black-box oracle
//! probing; see [`decode`] for the exact rules used.
//!
//! Known remaining gaps: alpha planes, profile-default
//! quantisation matrices (`headerSize=20`, byte 27 selecting
//! defaults), slice resolutions other than height 1 with width
//! 1/2/4/8 macroblocks, interlaced frames and frame versions
//! > 1 are rejected by name. Truncated or over-long segments
//! are hard errors (no silent zero-fill). Coefficients decode
//! bit-exactly (DC/AC VLC tables, scan order and slice tiling
//! verified against oracle-decoded coefficients), and the
//! separable integer butterfly IDCT is bit-exact on
//! single-coefficient patterns and solid content; on dense
//! multi-coefficient blocks its rounding differs from the
//! oracle's by 1 sample step (rarely 2, measured on a Standard-
//! profile testsrc2 probe: 11.5% of samples differing) on a
//! profile-dependent fraction of pixels (measured post-dither
//! proper streams: testsrc2 4444 4.31%, 4444XQ 5.15%,
//! mandelbrot 4444 5.52%, random 4444 9.78%, HQ 3.79%,
//! STD 11.54%, LT 4.75%, random HQ 5.18%; the 4:4:4 path runs
//! a 12-bit intermediate with ordered-dither conversion and
//! dequantised coefficients wrap to signed 14-bit, both
//! oracle-verified), so dense content is not yet
//! bit-exact overall — see the PR description for measured
//! per-case numbers. [`decode_frame`] derives IDCT saturation
//! bounds from the frame chroma format; raw streams whose
//! container profile tag disagrees with the frame chroma format
//! (e.g. 4:4:4-coded frames in a 4:2:2-profile container) should
//! use [`decode_frame_with_clamp`] with the profile's bounds
//! (the CLI does this from the MOV fourcc).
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

pub use decode::{decode_frame, decode_frame_with_clamp};
pub use error::{Error, Result};
pub use header::{parse_frame, Chroma, FrameHeader, SliceInfo};
