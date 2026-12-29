//! Decoding of one frame, on the caller's thread or on a worker.

use std::ops::Range;
use std::sync::Arc;

use crate::cdfs::Cdfs;
use crate::constants::*;
use crate::error::Result;
use crate::filter::Filters;
use crate::frame_data::{estimate_motion_field, FrameData, Motion};
use crate::parse::TileParser;
use crate::picture::{Parsed, Writer, INCOMPLETE};
use crate::recon::{Recon, References, Target};
use crate::side::Side;
use crate::simd::Pixel;
use crate::syntax::{Params, Records};

/// Everything needed to decode a frame.
pub struct Task {
    pub params: Params,
    /// The tiles of the frame, one after the other, and where each is.
    pub data: Vec<u8>,
    pub tiles: Vec<Range<usize>>,
    pub references: References,
    /// Whether to parse the frame before reconstructing it. That takes more
    /// memory, but lets frames that wait for the parsed state go on.
    pub parse_first: bool,
}

/// Buffers that a thread keeps from frame to frame.
#[derive(Default)]
pub struct Context {
    side: Side,
    bytes: Option<Box<Planes<u8>>>,
    words: Option<Box<Planes<u16>>>,
    records: Vec<Records>,
}

/// The part of the buffers that depends on the sample type.
struct Planes<P> {
    recon: Recon<P>,
    filters: Filters<P>,
    /// The frame before superresolution.
    coded: [Vec<P>; 3],
}

impl<P: Pixel> Default for Planes<P> {
    fn default() -> Self {
        Planes { recon: Default::default(), filters: Default::default(), coded: Default::default() }
    }
}

impl Task {
    /// Decodes the frame. The result is in the picture, as an error if there
    /// was one.
    pub fn run(self, mut writer: Writer, context: &mut Context) {
        let result = if writer.picture().is_bytes() {
            let mut planes = context.bytes.take().unwrap_or_default();
            let result = self.decode(&mut writer, &mut planes, &mut context.side, &mut context.records);
            context.bytes = Some(planes);
            result
        } else {
            let mut planes = context.words.take().unwrap_or_default();
            let result = self.decode(&mut writer, &mut planes, &mut context.side, &mut context.records);
            context.words = Some(planes);
            result
        };
        // Whether an incomplete reference was noticed depends on how far it
        // had come, so a frame fails with any of its references.
        let complete = self.references.iter().flatten().all(|picture| picture.finish().is_ok());
        let result = if complete { result } else { Err(INCOMPLETE) };
        let hdr = &self.params.hdr;
        if result.is_ok() && (hdr.show_frame || self.parse_first && hdr.showable_frame) {
            // Here it takes none of the time of the thread that asks for
            // pictures. Others can refer to this one meanwhile.
            writer.publish(hdr.frame_height as usize);
            writer.picture().prepare_grain();
        }
        writer.finish(result);
    }

    fn decode<P: Pixel>(
        &self,
        writer: &mut Writer,
        planes: &mut Planes<P>,
        side: &mut Side,
        records: &mut Vec<Records>,
    ) -> Result<()> {
        let hdr = self.params.hdr.clone();
        let (cdfs, prev_segments) = self.previous()?;
        let motions: Option<Vec<Arc<Motion>>> = hdr
            .use_ref_frame_mvs
            .then(|| {
                let of = |r: &Option<Arc<crate::picture::Picture>>| {
                    Ok(Arc::clone(&r.as_ref().ok_or(INCOMPLETE)?.parsed()?.motion))
                };
                self.references.iter().map(of).collect::<Result<_>>()
            })
            .transpose()?;
        let mut frame = FrameData::new(&self.params, std::mem::take(side), prev_segments);
        if let Some(motions) = &motions {
            estimate_motion_field(&self.params, motions, &mut frame.field);
        }
        let result = decode_tiles(self, writer, &frame, &cdfs, planes, records);
        *side = frame.side;
        result
    }

    /// The CDFs to start from and the segment map to predict from.
    #[allow(clippy::type_complexity)]
    fn previous(&self) -> Result<(Arc<Cdfs>, Option<Arc<crate::grid::Grid<u8>>>)> {
        let hdr = &self.params.hdr;
        if hdr.primary_ref_frame == PRIMARY_REF_NONE {
            return Ok((Arc::new(Cdfs::defaults(hdr.base_q_idx).clone()), None));
        }
        let picture = self.references[hdr.primary_ref_frame as usize].as_ref().ok_or(INCOMPLETE)?;
        let parsed = picture.parsed()?;
        Ok((Arc::clone(&parsed.cdfs), parsed.segments.clone()))
    }
}

fn decode_tiles<P: Pixel>(
    task: &Task,
    writer: &mut Writer,
    frame: &FrameData,
    cdfs: &Arc<Cdfs>,
    planes: &mut Planes<P>,
    records: &mut Vec<Records>,
) -> Result<()> {
    let hdr = &frame.params.hdr;
    let sb4 = frame.params.sb4;
    let mut saved = Arc::clone(cdfs);
    let count = hdr.tile_cols * if task.parse_first { frame.params.sb_rows() } else { 1 };
    if records.len() < count {
        records.resize_with(count, Default::default);
    }
    planes.start(frame, writer);
    for tile_row in 0..hdr.tile_rows {
        let mut parsers = Vec::with_capacity(hdr.tile_cols);
        for tile_col in 0..hdr.tile_cols {
            let range = task.tiles[tile_row * hdr.tile_cols + tile_col].clone();
            parsers.push(TileParser::new(frame, &task.data[range], cdfs, tile_row, tile_col)?);
        }
        for row in (hdr.mi_row_starts[tile_row]..hdr.mi_row_starts[tile_row + 1]).step_by(sb4) {
            let first = if task.parse_first { row / sb4 * hdr.tile_cols } else { 0 };
            let records = &mut records[first..first + hdr.tile_cols];
            for (parser, records) in parsers.iter_mut().zip(&mut *records) {
                // SAFETY: nothing else uses the side information of this
                // superblock row now, and `estimate_motion_field` is done.
                unsafe { parser.parse_row(frame, records) }?;
            }
            if !task.parse_first {
                // SAFETY: this thread does the parsing, and is done with
                // this row.
                unsafe { planes.superblock_row(frame, &task.references, row, records, writer) }?;
            }
        }
        for (tile_col, parser) in parsers.into_iter().enumerate() {
            if tile_row * hdr.tile_cols + tile_col == hdr.context_update_tile_id as usize
                && !hdr.disable_frame_end_update_cdf
            {
                let mut cdfs = parser.cdfs().clone();
                cdfs.reset_counts();
                saved = Arc::new(cdfs);
            }
            parser.finish()?;
        }
    }
    writer.publish_parsed(Parsed {
        cdfs: saved,
        motion: Arc::clone(&frame.motion),
        segments: frame.segments.clone(),
    });
    if task.parse_first {
        for (i, records) in records[..count].chunks_mut(hdr.tile_cols).enumerate() {
            // SAFETY: parsing is done.
            unsafe { planes.superblock_row(frame, &task.references, i * sb4, records, writer) }?;
        }
    }
    Ok(())
}

impl<P: Pixel> Planes<P> {
    fn start(&mut self, frame: &FrameData, writer: &mut Writer) {
        self.filters.start();
        let hdr = &frame.params.hdr;
        for (plane, coded) in self.coded.iter_mut().enumerate() {
            if hdr.use_superres && plane < frame.params.planes {
                let stride = coded_stride(frame, plane);
                coded.resize(stride * writer.planes::<P>()[plane].len() / writer.picture().stride(plane), P::default());
            } else if !hdr.use_superres {
                *coded = Vec::new();
            }
        }
    }

    /// Reconstructs and filters a superblock row that is parsed, and makes
    /// what is final available. `row` is in units of four luma samples.
    ///
    /// # Safety
    /// Nothing may write the parts of `frame.side` that belong to this
    /// superblock row and those above it.
    unsafe fn superblock_row(
        &mut self,
        frame: &FrameData,
        references: &References,
        row: usize,
        records: &[Records],
        writer: &mut Writer,
    ) -> Result<()> {
        let params = &frame.params;
        let hdr = &params.hdr;
        let end = (row + params.sb4).min(hdr.mi_rows) * MI_SIZE;
        let start = row * MI_SIZE;
        let Planes { recon, filters, coded } = self;
        let done = if hdr.use_superres {
            let stride = [0, 1, 2].map(|plane| coded_stride(frame, plane));
            let mut target = Target { planes: coded.each_mut().map(|v| &mut v[..]), stride, first: [0; 3] };
            for records in records {
                recon.tile_row(frame, references, row, records, &mut target)?;
            }
            recon.save_top(frame, end, &target);
            // SAFETY: passed on to the caller.
            unsafe { filters.superblock_row(frame, start, end, &mut target, Some(writer)) }
        } else {
            let stride = [0, 1, 2].map(|plane| writer.picture().stride(plane));
            let first = [0, 1, 2].map(|plane| writer.first_row(plane));
            let mut target = Target { planes: writer.planes(), stride, first };
            for records in records {
                recon.tile_row(frame, references, row, records, &mut target)?;
            }
            recon.save_top(frame, end, &target);
            // SAFETY: passed on to the caller.
            unsafe { filters.superblock_row(frame, start, end, &mut target, None) }
        };
        // Intra block copy may refer to any part of the frame, unfiltered.
        if !hdr.allow_intrabc {
            writer.publish(done.min(hdr.frame_height as usize));
        }
        Ok(())
    }
}

/// Row length of a plane before superresolution.
fn coded_stride(frame: &FrameData, plane: usize) -> usize {
    let (subx, _) = frame.params.sub(plane);
    if plane < frame.params.planes {
        (frame.params.hdr.mi_cols * MI_SIZE).next_multiple_of(64) >> subx
    } else {
        0
    }
}
