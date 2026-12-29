//! Frame decoding: OBUs in, colour planes out.
//!
//! [`Decoder`] takes a whole stream one OBU at a time. The functions below it
//! decode a single `OBU_FRAME` for callers that parse headers themselves.

use std::sync::Arc;

use crate::constants::*;
use crate::error::{Error, Result};
use crate::frame::{FrameHeader, FrameType, RefContext};
use crate::obu::{Obu, ObuType};
use crate::sequence::{ColorConfig, SequenceHeader};
use crate::tile::{Decoded, RefFrameData, TileDecoder};

/// Largest coded frame accepted, in luma samples: about twice the 35.7
/// million of level 6.3. Header fields alone allow 65536x65536, which a
/// few bytes of input could otherwise turn into gigabytes of buffers.
const MAX_FRAME_AREA: u64 = 1 << 26;

/// Decoder state carried across frames: reference frame buffers and their
/// order hints (section 5.5 / frame header processing state).
#[derive(Default)]
pub struct DecoderState {
    refs: [Option<Arc<RefFrameData>>; NUM_REF_FRAMES],
    ref_order_hint: [u32; NUM_REF_FRAMES],
    display: [Option<Arc<Decoded>>; NUM_REF_FRAMES],
    /// Sample format of everything stored above.
    color: Option<ColorConfig>,
}

impl DecoderState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Forget all reference frames (key frame with show_frame semantics).
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// The display-ready picture stored in a buffer slot (for
    /// `show_existing_frame` headers).
    pub fn display_frame(&self, slot: u8) -> Option<Decoded> {
        self.display
            .get(slot as usize)
            .and_then(|stored| stored.as_deref().cloned())
    }

    /// Show the picture in `slot` (`show_existing_frame`). Showing a key
    /// frame also reloads its state into every slot (section 7.21), so that
    /// decoding can start from it.
    pub fn show_existing(&mut self, slot: u8) -> Result<Decoded> {
        let slot = slot as usize;
        let picture = self.display_frame(slot as u8).ok_or(Error::Invalid(
            "show_existing_frame with no stored frame",
        ))?;
        if let Some(key) = self.refs[slot]
            .clone()
            .filter(|stored| stored.frame_type_code == KEY_FRAME)
        {
            let display = self.display[slot].clone();
            self.ref_order_hint = [key.order_hint; NUM_REF_FRAMES];
            self.refs = std::array::from_fn(|_| Some(key.clone()));
            self.display = std::array::from_fn(|_| display.clone());
        }
        Ok(picture)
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
                ctx.ref_render_width[i] = r.render_width;
                ctx.ref_render_height[i] = r.render_height;
                ctx.ref_film_grain_params[i] = r.film_grain.clone();
                ctx.ref_lf_ref_deltas[i] = r.loop_filter_ref_deltas;
                ctx.ref_lf_mode_deltas[i] = r.loop_filter_mode_deltas;
            }
        }
        ctx
    }

    fn store_frame(&mut self, hdr: &FrameHeader, data: RefFrameData, picture: &Decoded) {
        if hdr.refresh_frame_flags == 0 {
            return;
        }
        let data = Arc::new(data);
        let picture = Arc::new(picture.clone());
        for i in 0..NUM_REF_FRAMES {
            if hdr.refresh_frame_flags & (1u8 << i) != 0 {
                self.refs[i] = Some(data.clone());
                self.display[i] = Some(picture.clone());
                self.ref_order_hint[i] = hdr.order_hint;
            }
        }
    }

    /// The reference frames of `hdr` by buffer slot, checked against what
    /// prediction relies on: they exist, hold samples of the current format,
    /// and are within the scaling range (section 7.11.3.3).
    fn refs_for_frame(
        &self,
        seq: &SequenceHeader,
        hdr: &FrameHeader,
    ) -> Result<Vec<Option<Arc<RefFrameData>>>> {
        let mut out: Vec<Option<Arc<RefFrameData>>> = vec![None; NUM_REF_FRAMES];
        if hdr.frame_type.is_intra() {
            return Ok(out);
        }
        for &slot in &hdr.ref_frame_idx {
            let slot = slot as usize;
            let stored = self.refs[slot]
                .as_ref()
                .ok_or(Error::Invalid("reference to a frame that was not decoded"))?;
            if !same_samples(&stored.color, &seq.color) {
                return Err(Error::Invalid("reference frame has another sample format"));
            }
            if 2 * hdr.frame_width < stored.upscaled_width
                || 2 * hdr.frame_height < stored.frame_height
                || hdr.frame_width > 16 * stored.upscaled_width
                || hdr.frame_height > 16 * stored.frame_height
            {
                return Err(Error::Invalid("reference frame size is out of scaling range"));
            }
            out[slot] = Some(stored.clone());
        }
        Ok(out)
    }
}

/// Whether planes of one format can be read as the other.
fn same_samples(a: &ColorConfig, b: &ColorConfig) -> bool {
    (a.bit_depth, a.mono_chrome, a.subsampling_x, a.subsampling_y)
        == (b.bit_depth, b.mono_chrome, b.subsampling_x, b.subsampling_y)
}

/// A picture ready for output, with the format of its samples.
#[derive(Clone)]
pub struct Shown {
    pub picture: Decoded,
    pub color: ColorConfig,
}

/// A frame whose header has arrived but not yet all of its tiles.
struct PendingFrame {
    hdr: FrameHeader,
    /// Tile payloads in tile order, gathered from the tile groups.
    tiles: Vec<Vec<u8>>,
}

/// Decodes a stream of OBUs.
///
/// Frames may arrive as `OBU_FRAME` or as a frame header followed by any
/// number of tile groups. For a scalable stream, operating point 0 is decoded
/// and only its highest spatial layer present in each temporal unit is output.
#[derive(Default)]
pub struct Decoder {
    seq: Option<SequenceHeader>,
    state: DecoderState,
    pending: Option<PendingFrame>,
    /// Best picture so far of a temporal unit with spatial layers.
    held: Option<Shown>,
}

impl Decoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// The active sequence header.
    pub fn sequence(&self) -> Option<&SequenceHeader> {
        self.seq.as_ref()
    }

    /// Decode one OBU and return the picture it completes, if any.
    pub fn decode_obu(&mut self, obu: &Obu<'_>) -> Result<Option<Shown>> {
        match obu.obu_type {
            ObuType::SequenceHeader => {
                let seq = crate::sequence::parse_sequence_header(obu.payload)?;
                if self.seq.as_ref() != Some(&seq) {
                    // A new coded video sequence (section 7.5) refers to
                    // nothing before it.
                    self.state.clear();
                    self.pending = None;
                    self.seq = Some(seq);
                }
                return Ok(None);
            }
            ObuType::TemporalDelimiter => {
                self.pending = None;
                return Ok(self.held.take());
            }
            _ => {}
        }
        if !self.in_operating_point(obu) {
            return Ok(None);
        }
        let shown = match obu.obu_type {
            ObuType::Frame => {
                let shown = self.frame_header(obu)?;
                match &self.pending {
                    Some(frame) => {
                        let start = frame.hdr.header_bits.div_ceil(8);
                        let tiles = obu.payload.get(start..).ok_or(Error::UnexpectedEof)?;
                        self.tile_group(tiles)?
                    }
                    None => shown,
                }
            }
            // A second copy of the header adds nothing.
            ObuType::FrameHeader | ObuType::RedundantFrameHeader if self.pending.is_some() => None,
            ObuType::FrameHeader => self.frame_header(obu)?,
            ObuType::TileGroup => self.tile_group(obu.payload)?,
            ObuType::TileList => {
                return Err(Error::Unsupported("large scale tile decoding"));
            }
            _ => None,
        };
        let top_layer = self.top_spatial_layer();
        Ok(match shown {
            Some(shown) if obu.spatial_id < top_layer => {
                self.held = Some(shown);
                None
            }
            Some(shown) => {
                self.held = None;
                Some(shown)
            }
            None => None,
        })
    }

    /// The last picture of the stream, if it was waiting for another layer.
    pub fn flush(&mut self) -> Option<Shown> {
        self.pending = None;
        self.held.take()
    }

    fn operating_point_idc(&self) -> u16 {
        self.seq
            .as_ref()
            .and_then(|seq| seq.operating_points.first())
            .map_or(0, |point| point.idc)
    }

    /// Highest spatial layer of the operating point, 0 without scalability.
    fn top_spatial_layer(&self) -> u8 {
        let layers = self.operating_point_idc() >> 8;
        15u32.saturating_sub(layers.leading_zeros()) as u8
    }

    fn in_operating_point(&self, obu: &Obu<'_>) -> bool {
        let idc = self.operating_point_idc();
        idc == 0
            || !obu.has_extension
            || ((idc >> obu.temporal_id) & 1 != 0 && (idc >> (obu.spatial_id + 8)) & 1 != 0)
    }

    /// Parse a frame header. Either the frame then waits for its tiles, or
    /// the header showed an existing frame, which is returned.
    fn frame_header(&mut self, obu: &Obu<'_>) -> Result<Option<Shown>> {
        self.pending = None;
        let seq = self
            .seq
            .as_ref()
            .ok_or(Error::Invalid("frame before the sequence header"))?;
        let hdr = crate::frame::parse_uncompressed_header_with_refs(
            seq,
            obu.payload,
            obu.temporal_id,
            obu.spatial_id,
            &self.state.ref_context(),
        )?;
        if hdr.show_existing_frame {
            let picture = self.state.show_existing(hdr.frame_to_show_idx)?;
            return Ok(Some(Shown { picture, color: seq.color }));
        }
        self.pending = Some(PendingFrame { hdr, tiles: Vec::new() });
        Ok(None)
    }

    /// Take in a tile group, and decode the frame when it was the last one.
    fn tile_group(&mut self, data: &[u8]) -> Result<Option<Shown>> {
        let mut frame = self
            .pending
            .take()
            .ok_or(Error::Invalid("tile group without a frame header"))?;
        let seq = self
            .seq
            .as_ref()
            .ok_or(Error::Invalid("frame before the sequence header"))?;
        let (first, tiles) = split_tile_group(&frame.hdr, data)?;
        if first != frame.tiles.len() {
            return Err(Error::Invalid("tile groups are out of order"));
        }
        frame.tiles.extend(tiles.iter().map(|tile| tile.to_vec()));
        if frame.tiles.len() < frame.hdr.tile_cols * frame.hdr.tile_rows {
            self.pending = Some(frame);
            return Ok(None);
        }
        let tiles: Vec<&[u8]> = frame.tiles.iter().map(Vec::as_slice).collect();
        let picture = decode_tiles(seq, &frame.hdr, &tiles, &mut self.state)?;
        Ok(frame.hdr.show_frame.then_some(Shown { picture, color: seq.color }))
    }
}

/// Split a tile group (section 5.11.1) into its tiles; also returns the
/// number of the first one.
fn split_tile_group<'a>(hdr: &FrameHeader, data: &'a [u8]) -> Result<(usize, Vec<&'a [u8]>)> {
    let num_tiles = hdr.tile_cols * hdr.tile_rows;
    let mut br = crate::bitreader::BitReader::new(data);
    let (first, last) = if num_tiles > 1 && br.flag()? {
        let bits = (hdr.tile_cols_log2 + hdr.tile_rows_log2) as u32;
        (br.u(bits)? as usize, br.u(bits)? as usize)
    } else {
        (0, num_tiles - 1)
    };
    if first > last || last >= num_tiles {
        return Err(Error::Invalid("tile group range is outside the frame"));
    }
    let mut rest = &data[br.position().div_ceil(8)..];
    let mut tiles = Vec::with_capacity(last - first + 1);
    for _ in first..last {
        let bytes = rest
            .get(..hdr.tile_size_bytes)
            .ok_or(Error::Invalid("tile size is truncated"))?;
        let size = bytes.iter().rev().fold(0usize, |n, &b| (n << 8) | b as usize) + 1;
        rest = &rest[hdr.tile_size_bytes..];
        if size > rest.len() {
            return Err(Error::Invalid("tile data is truncated"));
        }
        let (tile, after) = rest.split_at(size);
        tiles.push(tile);
        rest = after;
    }
    if rest.is_empty() {
        return Err(Error::Invalid("tile data is truncated"));
    }
    tiles.push(rest);
    Ok((first, tiles))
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

/// Decode one frame from the payload of an `OBU_FRAME` that holds all of its
/// tiles, using and updating the reference-frame state.
pub fn decode_frame_with_state(
    seq: &SequenceHeader,
    hdr: &FrameHeader,
    frame_payload: &[u8],
    state: &mut DecoderState,
) -> Result<Decoded> {
    if hdr.show_existing_frame {
        return state.show_existing(hdr.frame_to_show_idx);
    }
    let data = frame_payload
        .get(hdr.header_bits.div_ceil(8)..)
        .ok_or(Error::Invalid("frame payload is truncated"))?;
    let (first, tiles) = split_tile_group(hdr, data)?;
    if first != 0 || tiles.len() != hdr.tile_cols * hdr.tile_rows {
        return Err(Error::Unsupported("frame split over tile groups; use Decoder"));
    }
    decode_tiles(seq, hdr, &tiles, state)
}

/// Bounds of a tile in 4x4 units: columns, then rows.
fn tile_bounds(hdr: &FrameHeader, tile_num: usize) -> (usize, usize, usize, usize) {
    let col = tile_num % hdr.tile_cols;
    let row = tile_num / hdr.tile_cols;
    (
        hdr.mi_col_starts[col],
        hdr.mi_col_starts[col + 1],
        hdr.mi_row_starts[row],
        hdr.mi_row_starts[row + 1],
    )
}

/// Decode every tile and return a decoder that holds the whole frame.
///
/// Tiles are independent (section 5.11.1), so they are shared out between
/// threads; each thread decodes its tiles into a frame of its own, and the
/// tile rectangles are then merged into the first thread's.
fn decode_all_tiles<'a>(
    seq: &SequenceHeader,
    hdr: &FrameHeader,
    tiles: &[&'a [u8]],
    refs: &[Option<Arc<RefFrameData>>],
) -> Result<Box<TileDecoder<'a>>> {
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(tiles.len());
    let run = |worker: usize| -> Result<Box<TileDecoder<'a>>> {
        let (c0, c1, r0, r1) = tile_bounds(hdr, worker);
        let mut td =
            Box::new(TileDecoder::new(seq, hdr, tiles[worker], c0, c1, r0, r1, refs.to_vec())?);
        let mut saved_cdf = None;
        for tile_num in (worker..tiles.len()).step_by(workers) {
            let (c0, c1, r0, r1) = tile_bounds(hdr, tile_num);
            td.set_tile_range(tiles[tile_num], c0, c1, r0, r1)?;
            td.decode_tile()?;
            td.finish()?;
            if tile_num == hdr.context_update_tile_id as usize {
                saved_cdf = Some(td.snapshot_cdf());
            }
        }
        if let Some(cdf) = &saved_cdf {
            td.restore_cdf(cdf);
        }
        Ok(td)
    };
    if workers == 1 {
        return run(0);
    }
    let results: Vec<Result<Box<TileDecoder<'a>>>> = std::thread::scope(|scope| {
        let run = &run;
        let handles: Vec<_> = (0..workers).map(|worker| scope.spawn(move || run(worker))).collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or(Err(Error::Invalid("tile thread panicked")))
            })
            .collect()
    });
    let mut decoders = results.into_iter().collect::<Result<Vec<_>>>()?;
    let others = decoders.split_off(1);
    let mut frame = decoders.remove(0);
    for (i, other) in others.iter().enumerate() {
        let worker = i + 1;
        for tile_num in (worker..tiles.len()).step_by(workers) {
            let (c0, c1, r0, r1) = tile_bounds(hdr, tile_num);
            frame.merge_tile(other, c0, c1, r0, r1);
        }
        if hdr.context_update_tile_id as usize % workers == worker {
            frame.restore_cdf(&other.snapshot_cdf());
        }
    }
    Ok(frame)
}

/// Decode a frame from all of its tiles and store it where the header asks.
fn decode_tiles(
    seq: &SequenceHeader,
    hdr: &FrameHeader,
    tiles: &[&[u8]],
    state: &mut DecoderState,
) -> Result<Decoded> {
    if hdr.frame_width as u64 * hdr.frame_height as u64 > MAX_FRAME_AREA {
        return Err(Error::Unsupported("frames larger than 67 million samples"));
    }
    if hdr.context_update_tile_id as usize >= tiles.len() {
        return Err(Error::Invalid("context_update_tile_id is outside the frame"));
    }
    if hdr.frame_type == FrameType::Key && hdr.show_frame {
        state.clear();
    }
    // Stored pictures of another format cannot be shown or referred to.
    if state.color.is_some_and(|color| !same_samples(&color, &seq.color)) {
        state.clear();
    }
    let refs = state.refs_for_frame(seq, hdr)?;
    if std::env::var("DBG").is_ok() { eprintln!("{:?} show={} q={} prim={} err={} nocdf={} noend={} refresh={:08b} idx={:?} oh={} filt={} mms={} mfmv={} hp={} sct={} intmv={} gm={:?} refsel={} skipm={} warp={} tx={:?} {}x{} seg={} tiles={}", hdr.frame_type,hdr.show_frame,hdr.base_q_idx,hdr.primary_ref_frame,hdr.error_resilient_mode,hdr.disable_cdf_update,hdr.disable_frame_end_update_cdf,hdr.refresh_frame_flags,hdr.ref_frame_idx,hdr.order_hint,hdr.interpolation_filter,hdr.is_motion_mode_switchable,hdr.use_ref_frame_mvs,hdr.allow_high_precision_mv,hdr.allow_screen_content_tools,hdr.force_integer_mv,hdr.gm_type,hdr.reference_select,hdr.skip_mode_present,hdr.allow_warped_motion,hdr.tx_mode,hdr.frame_width,hdr.frame_height,hdr.segmentation_enabled,tiles.len()); }
    let mut td = decode_all_tiles(seq, hdr, tiles, &refs)?;
    let ref_data = td.apply_filters_with_superres();
    td.apply_film_grain();
    let strides = [td.plane_stride(0), td.plane_stride(1), td.plane_stride(2)];
    let mut picture = td.into_decoded();
    // The decoder works on planes padded to whole 8x8 blocks; the picture is
    // UpscaledWidth x FrameHeight, tightly packed.
    picture.width = hdr.upscaled_width as usize;
    picture.height = hdr.frame_height as usize;
    for (p, stride) in strides.into_iter().enumerate() {
        let subx = (p > 0 && seq.color.subsampling_x) as usize;
        let suby = (p > 0 && seq.color.subsampling_y) as usize;
        let width = (picture.width + subx) >> subx;
        let height = (picture.height + suby) >> suby;
        let plane = &mut picture.planes[p];
        if stride != width {
            for y in 1..height {
                plane.copy_within(y * stride..y * stride + width, y * width);
            }
        }
        plane.truncate(width * height);
    }
    state.store_frame(hdr, ref_data, &picture);
    state.color = Some(seq.color);
    Ok(picture)
}
