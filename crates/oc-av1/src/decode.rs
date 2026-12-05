//! Top-level frame decoding: turn an OBU_FRAME payload into colour planes.

use crate::error::Result;
use crate::frame::FrameHeader;
use crate::sequence::SequenceHeader;
use crate::tile::{Decoded, TileDecoder};

/// Decode one intra frame from the payload of an `OBU_FRAME`.
///
/// The payload is the concatenation of the uncompressed header and the tile
/// group; the tile data begins at the first byte after the header.
pub fn decode_frame(
    seq: &SequenceHeader,
    hdr: &FrameHeader,
    frame_payload: &[u8],
) -> Result<Decoded> {
    if !hdr.frame_type.is_intra() {
        return Err(crate::error::Error::Unsupported(
            "only intra frames are implemented",
        ));
    }
    let tile_offset = std::env::var("OCAV1_TILE_OFFSET")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or((hdr.header_bits + 7) / 8);
    if tile_offset > frame_payload.len() {
        return Err(crate::error::Error::Invalid("frame payload is truncated"));
    }
    let tile_data = &frame_payload[tile_offset..];
    if std::env::var("OCAV1_DEBUG").is_ok() {
        eprintln!(
            "decode_frame header_bits={} tile_offset={} payload_len={} tile_len={} tile_first={:02x?}",
            hdr.header_bits,
            tile_offset,
            frame_payload.len(),
            tile_data.len(),
            &tile_data[..tile_data.len().min(8)]
        );
    }
    let mut td = TileDecoder::new(
        seq,
        hdr,
        tile_data,
        0,
        hdr.mi_cols,
        0,
        hdr.mi_rows,
    )?;
    td.decode_tile()?;
    let _ = td.finish();
    Ok(td.into_decoded())
}