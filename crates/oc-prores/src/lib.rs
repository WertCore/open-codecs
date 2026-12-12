//! oc-prores: a dependency-free Apple ProRes frame parser and
//! (pending) decoder, written from the Apple ProRes frame format.
//! FFmpeg's `prores_ks` encoder is used only as a black-box oracle
//! for testing — never as a source to copy from. See the "Hard
//! rules" section in the repository README.
//!
//! Scope today: complete, validated parsing of the frame header
//! (dimensions, chroma format, interlace flag, aspect ratio,
//! colour description, alpha channel type, the `u16` at bytes
//! 10–11 and byte 27 whose semantics the coefficient stage must
//! still resolve, and the embedded quantisation matrices when
//! present) and of the slice-size table, for the Proxy / LT /
//! Standard / HQ (4:2:2) and 4444 / 4444XQ (4:4:4, with or
//! without alpha) header layouts and for raw frames as carried
//! in QuickTime/MOV samples. Non-RAW ProRes is 10-bit by
//! definition for the accepted chroma codes; no header byte
//! stores a bit depth for those layouts (bytes 22–24 are the
//! colour description). Coefficient reconstruction (DC/AC VLC
//! decoding, dequantisation and the integer IDCT) is not
//! implemented yet: [`decode_frame`] rejects every well-formed
//! frame by name instead of misdecoding it. ProRes RAW layouts
//! (other chroma codes), interlaced frames, header sizes between
//! 21 and 147, and the no-matrices header form (`headerSize=20`)
//! are likewise rejected by name from the header alone.
//!
//! Planned sample output once decoding lands — raw planar
//! little-endian `u16` planes in Y, Cb, Cr (, alpha) order holding
//! 10-bit samples in the low bits, exactly the layout FFmpeg
//! writes for `yuv422p10le` / `yuv444p10le` / `yuva444p10le`
//! rawvideo. Chroma planes are `(width+1)/2 x height` for 4:2:2
//! and `width x height` for 4:4:4; the alpha plane (4444 only) is
//! `width x height`.
//!
//! No `oc-media` registry adapter is registered yet: the neutral
//! [`oc_media::Frame`] carries only Y/U/V planes, so 4444 alpha
//! would be lost through the registry. The CLI (`ocproresdecode`)
//! drives this crate directly until the neutral frame gains an
//! alpha plane.

pub mod decode;
pub mod error;
pub mod header;

pub use decode::decode_frame;
pub use error::{Error, Result};
pub use header::{parse_frame, Chroma, FrameHeader, SliceInfo};
