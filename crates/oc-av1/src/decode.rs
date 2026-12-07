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
    let tile_offset = (hdr.header_bits + 7) / 8;
    if tile_offset > frame_payload.len() {
        return Err(crate::error::Error::Invalid("frame payload is truncated"));
    }
    let tile_data = &frame_payload[tile_offset..];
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
    td.apply_filters()?;
    let mut img = td.into_decoded();
    // The decoder works on the MiCols/MiRows-padded plane size; the output
    // picture is FrameWidth x FrameHeight (section 7.18). Repack each plane
    // tightly at the cropped size.
    let fw = hdr.frame_width as usize;
    let fh = hdr.frame_height as usize;
    if fw != img.width || fh != img.height {
        let mi_w = img.width;
        for p in 0..3 {
            let subx = if p > 0 && seq.color.subsampling_x { 1 } else { 0 };
            let suby = if p > 0 && seq.color.subsampling_y { 1 } else { 0 };
            let pw = (fw + (1 << subx) - 1) >> subx;
            let ph = (fh + (1 << suby) - 1) >> suby;
            let stride = mi_w >> subx;
            let mut plane = vec![0u16; pw * ph];
            for y in 0..ph {
                let src = y * stride;
                plane[y * pw..(y + 1) * pw]
                    .copy_from_slice(&img.planes[p][src..src + pw]);
            }
            img.planes[p] = plane;
        }
        img.width = fw;
        img.height = fh;
    }
    Ok(img)
}