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
    if hdr.segmentation_enabled {
        return Err(crate::error::Error::Unsupported(
            "segmentation is not implemented",
        ));
    }
    if hdr.using_qmatrix {
        return Err(crate::error::Error::Unsupported(
            "quantizer matrices are not implemented",
        ));
    }
    if hdr.use_superres {
        return Err(crate::error::Error::Unsupported(
            "superres is not implemented",
        ));
    }
    let tile_offset = (hdr.header_bits + 7) / 8;
    if tile_offset > frame_payload.len() {
        return Err(crate::error::Error::Invalid("frame payload is truncated"));
    }
    // Tile group header (section 5.11.1): optional start/end tile ids,
    // then per-tile size fields (except for the last tile in the group).
    let num_tiles = hdr.tile_cols * hdr.tile_rows;
    let read_bits = |pos: usize, n: u32| -> u32 {
        let mut v = 0u32;
        for i in 0..n {
            let p = pos + i as usize;
            let bit = if p >> 3 < frame_payload.len() {
                (frame_payload[p >> 3] >> (7 - (p & 7))) & 1
            } else {
                0
            };
            v = (v << 1) | bit as u32;
        }
        v
    };
    let mut bit_pos = tile_offset * 8;
    let (tg_start, tg_end) = if num_tiles > 1 {
        let present = read_bits(bit_pos, 1);
        bit_pos += 1;
        if present != 0 {
            let tile_bits = (hdr.tile_cols_log2 + hdr.tile_rows_log2) as u32;
            let start = read_bits(bit_pos, tile_bits) as usize;
            bit_pos += tile_bits as usize;
            let end = read_bits(bit_pos, tile_bits) as usize;
            bit_pos += tile_bits as usize;
            (start, end)
        } else {
            (0, num_tiles - 1)
        }
    } else {
        (0, 0)
    };
    let mut offset = (bit_pos + 7) / 8;
    if offset > frame_payload.len() {
        return Err(crate::error::Error::Invalid("tile group is truncated"));
    }
    let mut tile_slices: Vec<&[u8]> = Vec::new();
    for tile_num in tg_start..=tg_end {
        let last = tile_num == tg_end;
        let size = if last {
            frame_payload.len() - offset
        } else {
            let nbytes = hdr.tile_size_bytes;
            if offset + nbytes > frame_payload.len() {
                return Err(crate::error::Error::Invalid("tile size is truncated"));
            }
            let mut v = 0usize;
            for i in 0..nbytes {
                v |= (frame_payload[offset + i] as usize) << (8 * i);
            }
            offset += nbytes;
            v + 1
        };
        if offset + size > frame_payload.len() {
            return Err(crate::error::Error::Invalid("tile data is truncated"));
        }
        tile_slices.push(&frame_payload[offset..offset + size]);
        offset += size;
    }
    if tile_slices.is_empty() {
        return Err(crate::error::Error::Invalid("empty tile group"));
    }
    let mut td = TileDecoder::new(
        seq,
        hdr,
        tile_slices[0],
        0,
        hdr.mi_cols,
        0,
        hdr.mi_rows,
    )?;
    for (i, slice) in tile_slices.iter().enumerate() {
        let tile_num = tg_start + i;
        let tile_col = tile_num % hdr.tile_cols;
        let tile_row = tile_num / hdr.tile_cols;
        td.set_tile_range(
            slice,
            hdr.mi_col_starts[tile_col],
            hdr.mi_col_starts[tile_col + 1],
            hdr.mi_row_starts[tile_row],
            hdr.mi_row_starts[tile_row + 1],
        )?;
        td.decode_tile()?;
        td.finish()?;
    }
    td.apply_filters()?;
    td.apply_film_grain();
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