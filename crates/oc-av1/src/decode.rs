//! Top-level frame decoding: turn an OBU_FRAME payload into colour planes.

use crate::constants::*;
use crate::error::Result;
use crate::frame::{FrameHeader, RefContext};
use crate::sequence::SequenceHeader;
use crate::tile::{Decoded, RefFrameData, TileDecoder};

/// Decoder state carried across frames: reference frame buffers and their
/// order hints (section 5.5 / frame header processing state).
pub struct DecoderState {
    refs: [Option<std::sync::Arc<RefFrameData>>; NUM_REF_FRAMES],
    ref_order_hint: [u32; NUM_REF_FRAMES],
    display: Vec<Option<Decoded>>,
}

impl Default for DecoderState {
    fn default() -> Self {
        Self {
            refs: Default::default(),
            ref_order_hint: [0; NUM_REF_FRAMES],
            display: (0..NUM_REF_FRAMES).map(|_| None).collect(),
        }
    }
}

impl DecoderState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Forget all reference frames (key frame with show_frame semantics).
    pub fn clear(&mut self) {
        self.refs = Default::default();
        self.ref_order_hint = [0; NUM_REF_FRAMES];
        self.display = (0..NUM_REF_FRAMES).map(|_| None).collect();
    }

    /// The display-ready picture stored in a buffer slot (for
    /// `show_existing_frame` headers).
    pub fn display_frame(&self, slot: u8) -> Option<Decoded> {
        self.display.get(slot as usize).and_then(|o| o.clone())
    }

    /// Build the parse-time reference context from the stored buffers.
    pub fn ref_context(&self) -> RefContext {
        let mut ctx = RefContext::default();
        ctx.ref_order_hint = self.ref_order_hint;
        for (i, slot) in self.refs.iter().enumerate() {
            if let Some(r) = slot {
                ctx.ref_upscaled_width[i] = r.upscaled_width;
                ctx.ref_frame_height[i] = r.frame_height;
                ctx.ref_gm_params[i] = r.gm_params;
                ctx.seg_feature_enabled[i] = r.seg_feature_enabled;
                ctx.seg_feature_data[i] = r.seg_feature_data;
                ctx.seg_feature_enabled[i] = r.seg_feature_enabled;
                ctx.seg_feature_data[i] = r.seg_feature_data;
                ctx.ref_render_width[i] = r.render_width;
                ctx.ref_render_height[i] = r.render_height;
                ctx.ref_film_grain_params[i] = r.film_grain.clone();
            }
        }
        ctx
    }

    fn store_frame(&mut self, hdr: &FrameHeader, data: RefFrameData) {
        let rc = std::sync::Arc::new(data);
        for i in 0..NUM_REF_FRAMES {
            if hdr.refresh_frame_flags & (1u8 << i) != 0 {
                self.refs[i] = Some(rc.clone());
                self.ref_order_hint[i] = hdr.order_hint;
            }
        }
    }

    fn refs_for_frame(&self, hdr: &FrameHeader) -> Vec<Option<std::sync::Arc<RefFrameData>>> {
        let mut out: Vec<Option<std::sync::Arc<RefFrameData>>> =
            (0..NUM_REF_FRAMES).map(|_| None).collect();
        for &slot in &hdr.ref_frame_idx {
            let s = slot as usize;
            if out[s].is_none() {
                out[s] = self.refs[s].clone();
            }
        }
        if hdr.primary_ref_frame != PRIMARY_REF_NONE {
            let s = hdr.ref_frame_idx[hdr.primary_ref_frame as usize] as usize;
            if out[s].is_none() {
                out[s] = self.refs[s].clone();
            }
        }
        out
    }
}

/// Decode one frame from the payload of an `OBU_FRAME` with no reference
/// state (intra frames only in practice).
pub fn decode_frame(
    seq: &SequenceHeader,
    hdr: &FrameHeader,
    frame_payload: &[u8],
) -> Result<Decoded> {
    let mut state = DecoderState::new();
    decode_frame_with_state(seq, hdr, frame_payload, &mut state)
}

/// Decode all tiles of a frame in parallel scoped threads (one decoder
/// per tile). Outlined so its large stack frame does not inflate the
/// caller's.
#[inline(never)]
fn decode_tiles_parallel<'a>(
    seq: &SequenceHeader,
    hdr: &FrameHeader,
    tile_slices: &[&'a [u8]],
    tg_start: usize,
    refs: &[Option<std::sync::Arc<RefFrameData>>],
) -> Result<Vec<Box<TileDecoder<'a>>>> {
    let num_tiles = tile_slices.len();
    let results: Vec<Result<Box<TileDecoder<'a>>>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(num_tiles);
        for (i, slice) in tile_slices.iter().enumerate() {
            let tile_num = tg_start + i;
            let tile_col = tile_num % hdr.tile_cols;
            let tile_row = tile_num / hdr.tile_cols;
            let (mc0, mc1) = (
                hdr.mi_col_starts[tile_col],
                hdr.mi_col_starts[tile_col + 1],
            );
            let (mr0, mr1) = (
                hdr.mi_row_starts[tile_row],
                hdr.mi_row_starts[tile_row + 1],
            );
            let refs_c = refs.to_vec();
            let slice_c = *slice;
            handles.push(scope.spawn(move || {
                let mut tdt = TileDecoder::new(seq, hdr, slice_c, mc0, mc1, mr0, mr1, refs_c)?;
                tdt.decode_tile()?;
                tdt.finish()?;
                Ok(Box::new(tdt))
            }));
        }
        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(r) => r,
                Err(_) => Err(crate::error::Error::Invalid("tile thread panicked")),
            })
            .collect()
    });
    let mut decoders = Vec::with_capacity(num_tiles);
    for r in results {
        decoders.push(r?);
    }
    Ok(decoders)
}

/// Decode one frame, using and updating the reference-frame state.
pub fn decode_frame_with_state(
    seq: &SequenceHeader,
    hdr: &FrameHeader,
    frame_payload: &[u8],
    state: &mut DecoderState,
) -> Result<Decoded> {
    if hdr.show_existing_frame {
        return state
            .display_frame(hdr.frame_to_show_idx)
            .ok_or(crate::error::Error::Invalid(
                "show_existing_frame with no stored frame",
            ));
    }
    if hdr.frame_type == crate::frame::FrameType::Key && hdr.show_frame {
        state.clear();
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
    let refs = state.refs_for_frame(hdr);
    let num_tiles = tile_slices.len();
    let nthreads = if num_tiles > 1 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(num_tiles)
    } else {
        1
    };
    let mut td = TileDecoder::new(
        seq,
        hdr,
        tile_slices[0],
        0,
        hdr.mi_cols,
        0,
        hdr.mi_rows,
        refs.clone(),
    )?;
    if nthreads > 1 {
        // Tiles are independent (section 5.11.1): decode them in parallel
        // scoped threads and merge each tile's state into the main decoder.
        let decoders = decode_tiles_parallel(seq, hdr, &tile_slices, tg_start, &refs)?;
        for (i, tdt) in decoders.iter().enumerate() {
            let tile_num = tg_start + i;
            let tile_col = tile_num % hdr.tile_cols;
            let tile_row = tile_num / hdr.tile_cols;
            td.merge_tile(
                tdt,
                hdr.mi_col_starts[tile_col],
                hdr.mi_col_starts[tile_col + 1],
                hdr.mi_row_starts[tile_row],
                hdr.mi_row_starts[tile_row + 1],
            );
            if tile_num == hdr.context_update_tile_id as usize {
                td.restore_cdf(&tdt.snapshot_cdf());
            }
        }
    } else {
        let mut saved_cdf = None;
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
            if tile_num == hdr.context_update_tile_id as usize {
                saved_cdf = Some(td.snapshot_cdf());
            }
        }
        if let Some(cdf) = &saved_cdf {
            td.restore_cdf(cdf);
        }
    }
    let ref_data = td.apply_filters_with_superres();
    td.apply_film_grain();
    let mut img = td.into_decoded();
    state.store_frame(hdr, ref_data);
    // The decoder works on the MiCols/MiRows-padded plane size; the output
    // picture is FrameWidth x FrameHeight (section 7.18). Repack each plane
    // tightly at the cropped size.
    let fw = if hdr.use_superres {
        hdr.upscaled_width as usize
    } else {
        hdr.frame_width as usize
    };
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
    for i in 0..NUM_REF_FRAMES {
        if hdr.refresh_frame_flags & (1u8 << i) != 0 {
            state.display[i] = Some(img.clone());
        }
    }
    Ok(img)
}
