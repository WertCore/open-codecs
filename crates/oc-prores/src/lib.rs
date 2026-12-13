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
//! spec-structured integer IDCT (fused dequant input, per-pass
//! rounding stages, per-format second pass) is bit-exact on
//! single-coefficient patterns, solid content, the DC grid,
//! and all crafted discriminators; on dense multi-coefficient
//! blocks a small residual of ±1 sample-step errors remains
//! (measured on dense encoder-stream probe subsets: 0.81% of
//! 4:4:4 samples and 0.38% of 4:2:2 samples differing, max
//! delta 1; the 4:4:4 path runs a 12-bit intermediate with
//! ordered-dither conversion and the fused dequant input
//! wraps to signed 16-bit, both oracle-verified). Accepted
//! domain (maintainer decision on PR #34; see `docs/details.md`):
//! dense content decodes within ±1 sample step of the oracle as
//! itemised in `details.md`. This crate must not be described as
//! bit-exact for dense ProRes; the ±1 residual is a recorded
//! exception to the differing-0 gate, scoped to `oc-prores` —
//! see the PR description for measured per-case numbers.
//! [`decode_frame`] derives IDCT saturation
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
