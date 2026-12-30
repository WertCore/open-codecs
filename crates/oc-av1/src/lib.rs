//! oc-av1: a dependency-free AV1 bitstream parser and entropy decoder.
//!
//! This is an independent implementation written from the normative AV1
//! specification. FFmpeg/libaom/dav1d are used only as black-box oracles for
//! bit-exactness and performance testing — never as a source to copy from.
//! See the "Hard rules" section in the repository README.
//!
//! The crate is the foundation of a from-scratch AV1 decoder:
//!
//! * [`bitreader`] — `f(n)`, `uvlc()`, `le(n)`, `leb128()`, `su(n)`, `ns(n)`.
//! * [`obu`] — OBU framing for the low-overhead bitstream format.
//! * [`sequence`] — `sequence_header_obu()` and `color_config()`.
//! * [`frame`] — `uncompressed_header()` (the intra/keyframe path).
//!
//! Reconstruction (partition, prediction, transforms, filters) builds on these
//! layers; a frame that needs a path which is not implemented is rejected by
//! name rather than decoded wrongly.

pub mod bitreader;
mod cdef;
pub mod cdf;
mod cdfs;
pub mod constants;
mod deblock;
pub mod decode;
pub mod error;
mod filter;
pub mod frame;
mod frame_data;
pub mod geom;
mod grain;
mod grid;
mod intra;
mod itx;
mod mc;
mod msac;
mod mvstack;
pub mod obu;
mod parse;
mod picture;
/// A transcription of the specification that tests compare with.
#[cfg(test)]
mod predict;
mod recon;
mod residual;
mod restore;
mod scan;
pub mod scans;
pub mod sequence;
mod side;
mod simd;
/// A transcription of the specification that tests compare with.
#[cfg(test)]
mod symbol;
mod syntax;
pub mod tables;
mod task;
mod threads;
/// A transcription of the specification that tests compare with.
#[cfg(test)]
mod transform;
mod view;
mod warp;

pub use decode::{
    decode_frame, decode_frame_with_state, Decoded, Decoder, DecoderState, Output, PlaneRef, Shown,
};
pub use error::{Error, Result};
pub use frame::{FrameHeader, FrameType};
pub use obu::{Obu, ObuType};
pub use sequence::{ColorConfig, SequenceHeader};

/// A parsed low-overhead AV1 stream: the sequence header plus every frame
/// header found. Tile data is not reconstructed yet.
#[derive(Clone, Debug)]
pub struct StreamInfo {
    pub sequence: SequenceHeader,
    pub frames: Vec<FrameHeader>,
}

impl StreamInfo {
    /// Width and height of the coded frames, in luma samples.
    pub fn size(&self) -> (u32, u32) {
        self.frames
            .first()
            .map(|f| (f.frame_width, f.frame_height))
            .unwrap_or((
                self.sequence.max_frame_width,
                self.sequence.max_frame_height,
            ))
    }
}

/// Parse a whole low-overhead bitstream buffer into sequence and frame headers.
pub fn parse_stream(data: &[u8]) -> Result<StreamInfo> {
    let obus = obu::parse_obus(data)?;
    let mut sequence: Option<SequenceHeader> = None;
    let mut frames = Vec::new();

    for obu in &obus {
        match obu.obu_type {
            ObuType::SequenceHeader => {
                sequence = Some(sequence::parse_sequence_header(obu.payload)?);
            }
            ObuType::Frame | ObuType::FrameHeader => {
                let seq = sequence
                    .as_ref()
                    .ok_or(Error::Invalid("frame OBU before the sequence header"))?;
                let header = frame::parse_uncompressed_header(
                    seq,
                    obu.payload,
                    obu.temporal_id,
                    obu.spatial_id,
                )?;
                frames.push(header);
            }
            _ => {}
        }
    }

    let sequence = sequence.ok_or(Error::Invalid("stream has no sequence header"))?;
    Ok(StreamInfo { sequence, frames })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_obu() -> Vec<u8> {
        // A libaom-av1 64x64, 8-bit, 4:2:0 keyframe encoded as OBUs:
        // temporal delimiter, sequence header, frame.
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/kf64.obu");
        std::fs::read(path).expect("read the committed keyframe asset")
    }

    #[test]
    fn parses_a_generated_keyframe() {
        let data = sample_obu();
        let info = parse_stream(&data).unwrap();
        assert_eq!(info.sequence.seq_profile, 0);
        assert_eq!(info.sequence.color.bit_depth, 8);
        assert_eq!(info.size(), (64, 64));
        assert_eq!(info.frames.len(), 1);
        let f = &info.frames[0];
        assert_eq!(f.frame_type, FrameType::Key);
        assert!(f.show_frame);
        assert_eq!(f.tile_cols, 1);
        assert_eq!(f.tile_rows, 1);
        assert_eq!(f.mi_cols, 16);
        assert_eq!(f.mi_rows, 16);
        assert_eq!(f.upscaled_width, 64);
        assert_eq!(f.frame_width, 64);
        assert_eq!(f.frame_height, 64);
    }
}
