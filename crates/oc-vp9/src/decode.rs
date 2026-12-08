//! Frame-level orchestration: compressed header, tiles, loop filter,
//! and output packing (spec sections 6.1, 8.8, 8.9).

use crate::compressed::{parse_compressed_header_intra, FrameProbs};
use crate::error::{Error, Result};
use crate::header::FrameHeader;
use crate::loopfilter::{apply_loop_filter, LoopFilterArrays};
use crate::tile::TileDecoder;

/// A decoded frame: tightly packed cropped planes.
#[derive(Clone, Debug)]
pub struct Decoded {
    pub planes: [Vec<u16>; 3],
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
}

/// Decode one frame's bytes (uncompressed header already parsed).
/// `show_existing_frame` headers are handled by the caller, which owns
/// the frame store.
pub fn decode_frame(
    data: &[u8],
    hdr: &FrameHeader,
    probs: &mut FrameProbs,
) -> Result<Decoded> {
    if hdr.show_existing_frame {
        return Err(Error::Unsupported("show_existing_frame handled by caller"));
    }
    let start = hdr.header_bits / 8;
    let end = start + hdr.header_size_in_bytes as usize;
    if end > data.len() {
        return Err(Error::UnexpectedEof);
    }
    parse_compressed_header_intra(hdr, probs, &data[start..end])?;
    let mut td = TileDecoder::new(hdr, probs);
    td.decode_tiles(&data[end..])?;
    let arrays = LoopFilterArrays {
        skips: &td.skips,
        tx_sizes: &td.tx_sizes,
        mi_sizes: &td.mi_sizes,
        segment_ids: &td.segment_ids,
        y_modes: &td.y_modes,
        ref_frames: &td.ref_frames,
        mi_cols: hdr.mi_cols as usize,
        mi_rows: hdr.mi_rows as usize,
    };
    apply_loop_filter(
        &mut td.planes,
        td.plane_w,
        td.plane_h,
        hdr,
        &arrays,
    );
    let max_val = (1i32 << hdr.bit_depth) - 1;
    let mut planes: [Vec<u16>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for plane in 0..3 {
        let (subx, suby) = if plane > 0 {
            (
                usize::from(hdr.subsampling_x),
                usize::from(hdr.subsampling_y),
            )
        } else {
            (0, 0)
        };
        let pw = ((hdr.frame_width as usize) + (1 << subx) - 1) >> subx;
        let ph = ((hdr.frame_height as usize) + (1 << suby) - 1) >> suby;
        let stride = td.plane_w[plane];
        let mut packed = vec![0u16; pw * ph];
        for row in 0..ph {
            let src = row * stride;
            for (dst, &v) in packed[row * pw..(row + 1) * pw]
                .iter_mut()
                .zip(td.planes[plane][src..src + pw].iter())
            {
                *dst = v.clamp(0, max_val) as u16;
            }
        }
        planes[plane] = packed;
    }
    Ok(Decoded {
        planes,
        width: hdr.frame_width,
        height: hdr.frame_height,
        bit_depth: hdr.bit_depth,
        subsampling_x: hdr.subsampling_x,
        subsampling_y: hdr.subsampling_y,
    })
}
