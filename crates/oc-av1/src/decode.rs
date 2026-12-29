//! Frame decoding: OBUs in, pictures out.
//!
//! [`Decoder`] takes a whole stream one OBU at a time. The functions below it
//! decode a single `OBU_FRAME` for callers that parse headers themselves.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use crate::constants::*;
use crate::error::{Error, Result};
use crate::frame::{FilmGrainParams, FrameHeader, FrameType, RefContext};
use crate::frame_data::Reference;
use crate::grain;
use crate::obu::{Obu, ObuType};
use crate::picture::{Picture, Pool, Writer, INCOMPLETE};
use crate::recon::References;
use crate::sequence::{ColorConfig, SequenceHeader};
use crate::simd::Pixel;
use crate::syntax::Params;
use crate::task::{Context, Task};
use crate::threads::Workers;

/// Largest coded frame accepted, in luma samples: about twice the 35.7
/// million of level 6.3. Header fields alone allow 65536x65536, which a
/// few bytes of input could otherwise turn into gigabytes of buffers.
const MAX_FRAME_AREA: u64 = 1 << 26;

/// A decoded frame: the colour planes, tightly packed, and their luma size.
#[derive(Clone)]
pub struct Decoded {
    pub planes: [Vec<u16>; 3],
    pub width: usize,
    pub height: usize,
}

/// A picture ready for output, with the format of its samples.
#[derive(Clone)]
pub struct Shown {
    pub picture: Decoded,
    pub color: ColorConfig,
}

/// A plane of an [`Output`]: rows are `stride` samples apart.
#[derive(Clone, Copy)]
pub enum PlaneRef<'a> {
    /// Samples of eight bits.
    Bytes { samples: &'a [u8], stride: usize },
    Words { samples: &'a [u16], stride: usize },
}

/// A picture ready for output that still shares its samples with the decoder.
pub struct Output {
    picture: Arc<Picture>,
    /// The planes with film grain, if the picture has any.
    grained: Option<Grained>,
}

enum Grained {
    Bytes([Vec<u8>; 3]),
    Words([Vec<u16>; 3]),
}

impl Output {
    /// Applies film grain, which later frames do not see. `None` if the
    /// picture is not complete.
    fn new(picture: Arc<Picture>) -> Option<Output> {
        picture.finish().ok()?;
        let params = picture.hdr.film_grain.as_ref().filter(|params| params.apply_grain);
        let grained = params.and_then(|params| {
            Some(if picture.is_bytes() {
                Grained::Bytes(add_grain(&picture, params)?)
            } else {
                Grained::Words(add_grain(&picture, params)?)
            })
        });
        Some(Output { picture, grained })
    }

    pub fn width(&self) -> usize {
        self.picture.hdr.upscaled_width as usize
    }

    pub fn height(&self) -> usize {
        self.picture.hdr.frame_height as usize
    }

    pub fn color(&self) -> ColorConfig {
        self.picture.color
    }

    /// Width and height of a plane, zero for one that does not exist.
    pub fn plane_size(&self, plane: usize) -> (usize, usize) {
        self.picture.size(plane)
    }

    pub fn plane(&self, plane: usize) -> PlaneRef<'_> {
        let (_, height) = self.picture.size(plane);
        let stride = self.picture.stride(plane);
        // An `Output` is only made of complete pictures.
        match &self.grained {
            Some(Grained::Bytes(planes)) => PlaneRef::Bytes { samples: &planes[plane], stride },
            Some(Grained::Words(planes)) => PlaneRef::Words { samples: &planes[plane], stride },
            None if self.picture.is_bytes() => {
                PlaneRef::Bytes { samples: self.picture.rows(plane, 0..height).unwrap_or(&[]), stride }
            }
            None => PlaneRef::Words { samples: self.picture.rows(plane, 0..height).unwrap_or(&[]), stride },
        }
    }

    /// A copy in 16 bits. The chroma planes of a monochrome picture are 0.
    pub fn to_shown(&self) -> Shown {
        let color = self.color();
        let planes = [0, 1, 2].map(|plane| {
            let (width, height) = self.plane_size(plane);
            let mut out = Vec::new();
            if width == 0 {
                let size = |size: usize, sub: bool| (size + sub as usize) >> sub as usize;
                out.resize(
                    size(self.width(), color.subsampling_x) * size(self.height(), color.subsampling_y),
                    0,
                );
                return out;
            }
            out.reserve_exact(width * height);
            match self.plane(plane) {
                PlaneRef::Bytes { samples, stride } => {
                    for row in samples.chunks(stride).take(height) {
                        out.extend(row[..width].iter().map(|&v| v as u16));
                    }
                }
                PlaneRef::Words { samples, stride } => {
                    for row in samples.chunks(stride).take(height) {
                        out.extend_from_slice(&row[..width]);
                    }
                }
            }
            out
        });
        let picture = Decoded { planes, width: self.width(), height: self.height() };
        Shown { picture, color }
    }
}

/// A copy of the picture with film grain.
fn add_grain<P: Pixel>(picture: &Picture, params: &FilmGrainParams) -> Option<[Vec<P>; 3]> {
    let mut planes: [Vec<P>; 3] = Default::default();
    for (plane, copy) in planes.iter_mut().enumerate() {
        *copy = picture.rows::<P>(plane, 0..picture.size(plane).1)?.to_vec();
    }
    let (width, height) = picture.size(0);
    let stride = [0, 1, 2].map(|plane| picture.stride(plane));
    let samples = planes.each_mut().map(|plane| &mut plane[..]);
    grain::apply(grain::Planes { samples, stride, width, height }, &picture.color, params);
    Some(planes)
}

/// Decoder state carried across frames: the reference pictures.
#[derive(Default)]
pub struct DecoderState {
    refs: [Option<Arc<Picture>>; NUM_REF_FRAMES],
    pool: Arc<Pool>,
    context: Context,
}

impl DecoderState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Forget all reference frames (key frame with show_frame semantics).
    pub fn clear(&mut self) {
        self.refs = Default::default();
    }

    /// The display-ready picture stored in a buffer slot (for
    /// `show_existing_frame` headers).
    pub fn display_frame(&self, slot: u8) -> Option<Decoded> {
        let picture = self.refs.get(slot as usize)?.clone()?;
        Some(Output::new(picture)?.to_shown().picture)
    }

    /// Show the picture in `slot` (`show_existing_frame`). Showing a key
    /// frame also reloads its state into every slot (section 7.21), so that
    /// decoding can start from it.
    pub fn show_existing(&mut self, slot: u8) -> Result<Decoded> {
        let picture = self.reload(slot)?;
        Ok(Output::new(picture).ok_or(INCOMPLETE)?.to_shown().picture)
    }

    fn reload(&mut self, slot: u8) -> Result<Arc<Picture>> {
        let picture = self.refs[slot as usize]
            .clone()
            .ok_or(Error::Invalid("show_existing_frame with no stored frame"))?;
        if picture.hdr.frame_type == FrameType::Key {
            self.refs = std::array::from_fn(|_| Some(picture.clone()));
        }
        Ok(picture)
    }

    /// Build the parse-time reference context from the stored buffers.
    pub fn ref_context(&self) -> RefContext {
        let mut ctx = RefContext::default();
        for (i, picture) in self.refs.iter().enumerate() {
            let Some(hdr) = picture.as_ref().map(|picture| &picture.hdr) else { continue };
            ctx.ref_order_hint[i] = hdr.order_hint;
            ctx.ref_upscaled_width[i] = hdr.upscaled_width;
            ctx.ref_frame_height[i] = hdr.frame_height;
            ctx.ref_gm_params[i] = hdr.gm_params;
            ctx.seg_feature_enabled[i] = hdr.seg_feature_enabled;
            ctx.seg_feature_data[i] = hdr.seg_feature_data;
            ctx.ref_render_width[i] = hdr.render_width;
            ctx.ref_render_height[i] = hdr.render_height;
            ctx.ref_film_grain_params[i] = hdr.film_grain.clone();
            ctx.ref_lf_ref_deltas[i] = hdr.loop_filter_ref_deltas;
            ctx.ref_lf_mode_deltas[i] = hdr.loop_filter_mode_deltas;
        }
        ctx
    }

    fn store(&mut self, picture: &Arc<Picture>) {
        for (i, slot) in self.refs.iter_mut().enumerate() {
            if picture.hdr.refresh_frame_flags >> i & 1 != 0 {
                *slot = Some(Arc::clone(picture));
            }
        }
    }

    /// The reference pictures of `hdr`, checked against what prediction
    /// relies on: they exist, hold samples of the current format, and are
    /// within the scaling range (section 7.11.3.3).
    fn references(&self, seq: &SequenceHeader, hdr: &FrameHeader) -> Result<References> {
        let mut out = References::default();
        if hdr.frame_type.is_intra() {
            return Ok(out);
        }
        for (out, &slot) in out.iter_mut().zip(&hdr.ref_frame_idx) {
            let stored = self.refs[slot as usize]
                .as_ref()
                .ok_or(Error::Invalid("reference to a frame that was not decoded"))?;
            if !same_samples(&stored.color, &seq.color) {
                return Err(Error::Invalid("reference frame has another sample format"));
            }
            let (width, height) = (stored.hdr.upscaled_width, stored.hdr.frame_height);
            if 2 * hdr.frame_width < width
                || 2 * hdr.frame_height < height
                || hdr.frame_width > 16 * width
                || hdr.frame_height > 16 * height
            {
                return Err(Error::Invalid("reference frame size is out of scaling range"));
            }
            *out = Some(Arc::clone(stored));
        }
        Ok(out)
    }

    /// Everything that can be checked and set up before decoding a frame.
    fn prepare(
        &mut self,
        seq: &SequenceHeader,
        hdr: &FrameHeader,
        data: Vec<u8>,
        tiles: Vec<Range<usize>>,
        parse_first: bool,
    ) -> Result<(Task, Arc<Picture>)> {
        if hdr.frame_width as u64 * hdr.frame_height as u64 > MAX_FRAME_AREA {
            return Err(Error::Unsupported("frames larger than 67 million samples"));
        }
        if hdr.context_update_tile_id as usize >= tiles.len() {
            return Err(Error::Invalid("context_update_tile_id is outside the frame"));
        }
        // Pictures of another format cannot be shown or referred to.
        let other = |picture: &Arc<Picture>| !same_samples(&picture.color, &seq.color);
        if (hdr.frame_type == FrameType::Key && hdr.show_frame) || self.refs.iter().flatten().any(other) {
            self.clear();
        }
        let references = self.references(seq, hdr)?;
        let known: Vec<Reference> = references
            .iter()
            .flatten()
            .map(|picture| Reference {
                order_hint: picture.hdr.order_hint,
                width: picture.hdr.upscaled_width,
                height: picture.hdr.frame_height,
            })
            .collect();
        let params = Params::new(seq, hdr, &known);
        let picture = Arc::new(Picture::new(hdr.clone(), seq.color, &self.pool));
        Ok((Task { params, data, tiles, references, parse_first }, picture))
    }
}

/// Whether planes of one format can be read as the other.
fn same_samples(a: &ColorConfig, b: &ColorConfig) -> bool {
    (a.bit_depth, a.mono_chrome, a.subsampling_x, a.subsampling_y)
        == (b.bit_depth, b.mono_chrome, b.subsampling_x, b.subsampling_y)
}

/// A frame whose header has arrived but not yet all of its tiles.
struct PendingFrame {
    hdr: FrameHeader,
    /// Tile payloads in tile order, gathered from the tile groups.
    data: Vec<u8>,
    tiles: Vec<Range<usize>>,
}

/// What the decoder has to report, in the order of the stream.
enum Event {
    /// The frame was handed out for decoding, and may still fail.
    Decoding(Arc<Picture>),
    Show(Arc<Picture>),
    Failed(Error),
}

/// Decodes a stream of OBUs.
///
/// Frames may arrive as `OBU_FRAME` or as a frame header followed by any
/// number of tile groups. For a scalable stream, operating point 0 is decoded
/// and only its highest spatial layer present in each temporal unit is output.
///
/// With more than one thread, pictures and errors come out some calls later,
/// but the same ones and in the same order. Call [`Decoder::flush`] until it
/// returns `None` at the end of the stream.
#[derive(Default)]
pub struct Decoder {
    seq: Option<SequenceHeader>,
    state: DecoderState,
    pending: Option<PendingFrame>,
    /// Best picture so far of a temporal unit with spatial layers.
    held: Option<Arc<Picture>>,
    events: VecDeque<Event>,
    workers: Option<Workers<Context>>,
}

impl Decoder {
    /// A decoder that works on the calling thread.
    pub fn new() -> Self {
        Self::default()
    }

    /// A decoder with `threads` threads, each of which decodes a frame.
    pub fn with_threads(threads: usize) -> Self {
        Decoder { workers: (threads > 1).then(|| Workers::new(threads)), ..Self::default() }
    }

    /// The active sequence header.
    pub fn sequence(&self) -> Option<&SequenceHeader> {
        self.seq.as_ref()
    }

    /// Decode one OBU and return a picture that is ready, if any.
    pub fn decode_obu(&mut self, obu: &Obu<'_>) -> Result<Option<Shown>> {
        Ok(self.decode_output(obu)?.map(|output| output.to_shown()))
    }

    /// The next picture that is left at the end of the stream. Frames that
    /// failed are passed over; [`Decoder::finish`] reports them.
    pub fn flush(&mut self) -> Option<Shown> {
        loop {
            match self.finish() {
                Ok(output) => return output.map(|output| output.to_shown()),
                Err(_) => continue,
            }
        }
    }

    /// Like [`Decoder::decode_obu`], without a copy of the samples.
    pub fn decode_output(&mut self, obu: &Obu<'_>) -> Result<Option<Output>> {
        if let Err(error) = self.take(obu) {
            self.events.push_back(Event::Failed(error));
        }
        // Every thread has a frame, and there is one to take up next.
        let ahead = self.workers.as_ref().map_or(0, |workers| workers.count() + 1);
        self.next_output(ahead)
    }

    /// The next picture or error that is left at the end of the stream.
    pub fn finish(&mut self) -> Result<Option<Output>> {
        self.pending = None;
        self.events.extend(self.held.take().map(Event::Show));
        self.next_output(0)
    }

    /// The next thing to report, leaving up to `ahead` frames undecided.
    fn next_output(&mut self, ahead: usize) -> Result<Option<Output>> {
        while let Some(event) = self.events.front() {
            if let Event::Decoding(_) = event {
                let undecided = |event: &&Event| matches!(event, Event::Decoding(_));
                if self.events.iter().filter(undecided).count() <= ahead {
                    return Ok(None);
                }
            }
            match self.events.pop_front() {
                Some(Event::Decoding(picture)) => picture.finish()?,
                Some(Event::Failed(error)) => return Err(error),
                // The error of a frame is reported once, where it is decoded.
                Some(Event::Show(picture)) => {
                    if let Some(output) = Output::new(picture) {
                        return Ok(Some(output));
                    }
                }
                None => {}
            }
        }
        Ok(None)
    }

    fn take(&mut self, obu: &Obu<'_>) -> Result<()> {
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
                return Ok(());
            }
            ObuType::TemporalDelimiter => {
                self.pending = None;
                self.events.extend(self.held.take().map(Event::Show));
                return Ok(());
            }
            _ => {}
        }
        if !self.in_operating_point(obu) {
            return Ok(());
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
        if let Some(shown) = shown {
            if obu.spatial_id < self.top_spatial_layer() {
                self.held = Some(shown);
            } else {
                self.held = None;
                self.events.push_back(Event::Show(shown));
            }
        }
        Ok(())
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
    fn frame_header(&mut self, obu: &Obu<'_>) -> Result<Option<Arc<Picture>>> {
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
            return self.state.reload(hdr.frame_to_show_idx).map(Some);
        }
        self.pending = Some(PendingFrame { hdr, data: Vec::new(), tiles: Vec::new() });
        Ok(None)
    }

    /// Take in a tile group, and decode the frame when it was the last one.
    /// Returns the picture if it is to be shown.
    fn tile_group(&mut self, data: &[u8]) -> Result<Option<Arc<Picture>>> {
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
        for tile in tiles {
            let start = frame.data.len();
            frame.data.extend_from_slice(tile);
            frame.tiles.push(start..frame.data.len());
        }
        if frame.tiles.len() < frame.hdr.tile_cols * frame.hdr.tile_rows {
            self.pending = Some(frame);
            return Ok(None);
        }
        let PendingFrame { hdr, data, tiles } = frame;
        let (task, picture) = self.state.prepare(seq, &hdr, data, tiles, self.workers.is_some())?;
        // Later frames refer to the picture whether it succeeds or not, which
        // is not known yet with several threads.
        self.state.store(&picture);
        self.events.push_back(Event::Decoding(Arc::clone(&picture)));
        let writer = Writer::new(&picture);
        match &self.workers {
            Some(workers) => workers.run(move |context| task.run(writer, context)),
            None => task.run(writer, &mut self.state.context),
        }
        Ok(hdr.show_frame.then_some(picture))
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
    let mut end = 0;
    let ranges = tiles.iter().map(|tile| {
        end += tile.len();
        end - tile.len()..end
    });
    let ranges = ranges.collect();
    let (task, picture) = state.prepare(seq, hdr, tiles.concat(), ranges, false)?;
    task.run(Writer::new(&picture), &mut state.context);
    picture.finish()?;
    state.store(&picture);
    Ok(Output::new(picture).ok_or(INCOMPLETE)?.to_shown().picture)
}
