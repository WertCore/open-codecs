//! Decoding of one frame, on the caller's thread or on a worker.

use std::ops::Range;
use std::sync::{Arc, Mutex};

use crate::cdfs::Cdfs;
use crate::constants::*;
use crate::error::{Error, Result};
use crate::filter::Filters;
use crate::frame::FrameHeader;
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
    /// How many threads there are. With more than one, the frame is parsed
    /// before it is reconstructed. That takes more memory, but lets frames
    /// that wait for the parsed state go on.
    pub threads: usize,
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
        Planes {
            recon: Default::default(),
            filters: Default::default(),
            coded: Default::default(),
        }
    }
}

impl Task {
    /// Decodes the frame. The result is in the picture, as an error if there
    /// was one.
    pub fn run(self, mut writer: Writer, context: &mut Context) {
        let result = if writer.picture().is_bytes() {
            let mut planes = context.bytes.take().unwrap_or_default();
            let result = self.decode(
                &mut writer,
                &mut planes,
                &mut context.side,
                &mut context.records,
            );
            context.bytes = Some(planes);
            result
        } else {
            let mut planes = context.words.take().unwrap_or_default();
            let result = self.decode(
                &mut writer,
                &mut planes,
                &mut context.side,
                &mut context.records,
            );
            context.words = Some(planes);
            result
        };
        // Whether an incomplete reference was noticed depends on how far it
        // had come, so a frame fails with any of its references.
        let complete = self
            .references
            .iter()
            .flatten()
            .all(|picture| picture.finish().is_ok());
        let result = if complete { result } else { Err(INCOMPLETE) };
        let hdr = &self.params.hdr;
        if result.is_ok() && (hdr.show_frame || self.threads > 1 && hdr.showable_frame) {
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

    fn parser(
        &self,
        frame: &FrameData,
        cdfs: &Cdfs,
        tile_row: usize,
        tile_col: usize,
    ) -> Result<TileParser<&[u8]>> {
        let range = self.tiles[tile_row * frame.params.hdr.tile_cols + tile_col].clone();
        TileParser::new(frame, &self.data[range], cdfs, tile_row, tile_col)
    }

    /// The CDFs to start from and the segment map to predict from.
    #[allow(clippy::type_complexity)]
    fn previous(&self) -> Result<(Arc<Cdfs>, Option<Arc<crate::grid::Grid<u8>>>)> {
        let hdr = &self.params.hdr;
        if hdr.primary_ref_frame == PRIMARY_REF_NONE {
            return Ok((Arc::new(Cdfs::defaults(hdr.base_q_idx).clone()), None));
        }
        let picture = self.references[hdr.primary_ref_frame as usize]
            .as_ref()
            .ok_or(INCOMPLETE)?;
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
    let (sb4, sb_rows) = (frame.params.sb4, frame.params.sb_rows());
    if task.threads > 1 {
        // The rows of one column of tiles after those of the other.
        records.resize_with(
            (hdr.tile_cols * sb_rows).max(records.len()),
            Default::default,
        );
        let saved = parse_tiles(task, frame, cdfs, records)?;
        publish_parsed(writer, frame, saved);
        planes.start(frame, writer);
        for i in 0..sb_rows {
            let row = records.iter().skip(i).step_by(sb_rows).take(hdr.tile_cols);
            // SAFETY: parsing is done.
            unsafe { planes.superblock_row(frame, &task.references, i * sb4, row, writer) }?;
        }
        return Ok(());
    }
    planes.start(frame, writer);
    let mut saved = Arc::clone(cdfs);
    records.resize_with(hdr.tile_cols.max(records.len()), Default::default);
    let records = &mut records[..hdr.tile_cols];
    for tile_row in 0..hdr.tile_rows {
        let parser = |tile_col| task.parser(frame, cdfs, tile_row, tile_col);
        let mut parsers = (0..hdr.tile_cols).map(parser).collect::<Result<Vec<_>>>()?;
        for row in (hdr.mi_row_starts[tile_row]..hdr.mi_row_starts[tile_row + 1]).step_by(sb4) {
            for (parser, records) in parsers.iter_mut().zip(&mut *records) {
                // SAFETY: nothing else uses the side information of this
                // superblock row now, and the motion field is complete.
                unsafe { parser.parse_row(frame, records) }?;
            }
            // SAFETY: this thread does the parsing, and is done with this row.
            unsafe { planes.superblock_row(frame, &task.references, row, records.iter(), writer) }?;
        }
        for (tile_col, parser) in parsers.into_iter().enumerate() {
            if let Some(cdfs) = finish_tile(hdr, parser, tile_row, tile_col)? {
                saved = cdfs;
            }
        }
    }
    publish_parsed(writer, frame, saved);
    Ok(())
}

fn publish_parsed(writer: &Writer, frame: &FrameData, cdfs: Arc<Cdfs>) {
    let motion = Arc::clone(&frame.motion);
    writer.publish_parsed(Parsed {
        cdfs,
        motion,
        segments: frame.segments.clone(),
    });
}

/// Checks the end of a tile. Returns its CDFs if they are those that later
/// frames start from.
fn finish_tile(
    hdr: &FrameHeader,
    parser: TileParser<&[u8]>,
    tile_row: usize,
    tile_col: usize,
) -> Result<Option<Arc<Cdfs>>> {
    let is_saved = tile_row * hdr.tile_cols + tile_col == hdr.context_update_tile_id as usize
        && !hdr.disable_frame_end_update_cdf;
    let cdfs = is_saved.then(|| {
        let mut cdfs = parser.cdfs().clone();
        cdfs.reset_counts();
        Arc::new(cdfs)
    });
    parser.finish()?;
    Ok(cdfs)
}

/// Parses all tiles, on several threads if there are several. `records` has
/// the superblock rows of each column of tiles in turn.
fn parse_tiles(
    task: &Task,
    frame: &FrameData,
    cdfs: &Arc<Cdfs>,
    records: &mut [Records],
) -> Result<Arc<Cdfs>> {
    let hdr = &frame.params.hdr;
    let (sb4, sb_rows) = (frame.params.sb4, frame.params.sb_rows());
    let mut jobs = Vec::with_capacity(hdr.tile_cols * hdr.tile_rows);
    for (tile_col, mut rest) in records.chunks_mut(sb_rows).take(hdr.tile_cols).enumerate() {
        for tile_row in 0..hdr.tile_rows {
            let rows =
                (hdr.mi_row_starts[tile_row + 1] - hdr.mi_row_starts[tile_row]).div_ceil(sb4);
            let (records, others) = rest.split_at_mut(rows);
            rest = others;
            jobs.push((tile_row, tile_col, records));
        }
    }
    // An error comes with where it was, so that it is the same one as without
    // threads: that of the first superblock row, and there of the first tile.
    type Parsed = std::result::Result<Option<Arc<Cdfs>>, ([usize; 3], Error)>;
    let run = |(tile_row, tile_col, records): (usize, usize, &mut [Records])| -> Parsed {
        let failed = |row: usize| move |error| ([tile_row, row, tile_col], error);
        let mut parser = task
            .parser(frame, cdfs, tile_row, tile_col)
            .map_err(failed(0))?;
        let count = records.len();
        for (row, records) in records.iter_mut().enumerate() {
            // SAFETY: tiles write to separate parts of the side information,
            // nothing reads it before all are done, and the motion field is
            // complete.
            unsafe { parser.parse_row(frame, records) }.map_err(failed(1 + row))?;
        }
        finish_tile(hdr, parser, tile_row, tile_col).map_err(failed(1 + count))
    };
    let threads = task.threads.min(jobs.len());
    let results: Vec<Parsed> = if threads > 1 {
        let jobs = Mutex::new(jobs.into_iter());
        let work = || -> Vec<Parsed> {
            let next = || jobs.lock().unwrap_or_else(|e| e.into_inner()).next();
            std::iter::from_fn(next).map(run).collect()
        };
        std::thread::scope(|scope| {
            let others: Vec<_> = (1..threads).map(|_| scope.spawn(work)).collect();
            let mut results = work();
            for other in others {
                match other.join() {
                    Ok(more) => results.extend(more),
                    Err(panic) => std::panic::resume_unwind(panic),
                }
            }
            results
        })
    } else {
        jobs.into_iter().map(run).collect()
    };
    let (mut saved, mut first) = (Arc::clone(cdfs), None::<([usize; 3], Error)>);
    for result in results {
        match result {
            Ok(Some(cdfs)) => saved = cdfs,
            Ok(None) => {}
            Err(error) if first.as_ref().map_or(true, |first| error.0 < first.0) => {
                first = Some(error)
            }
            Err(_) => {}
        }
    }
    first.map_or(Ok(saved), |(_, error)| Err(error))
}

impl<P: Pixel> Planes<P> {
    fn start(&mut self, frame: &FrameData, writer: &mut Writer) {
        writer.allocate();
        self.filters.start();
        let hdr = &frame.params.hdr;
        for (plane, coded) in self.coded.iter_mut().enumerate() {
            if hdr.use_superres && plane < frame.params.planes {
                let stride = coded_stride(frame, plane);
                coded.resize(
                    stride * writer.planes::<P>()[plane].len() / writer.picture().stride(plane),
                    P::default(),
                );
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
    unsafe fn superblock_row<'r>(
        &mut self,
        frame: &FrameData,
        references: &References,
        row: usize,
        records: impl Iterator<Item = &'r Records>,
        writer: &mut Writer,
    ) -> Result<()> {
        let params = &frame.params;
        let hdr = &params.hdr;
        let end = (row + params.sb4).min(hdr.mi_rows) * MI_SIZE;
        let start = row * MI_SIZE;
        let Planes {
            recon,
            filters,
            coded,
        } = self;
        let done = if hdr.use_superres {
            let stride = [0, 1, 2].map(|plane| coded_stride(frame, plane));
            let [y, u, v] = coded;
            let mut target = Target {
                planes: [&mut y[..], &mut u[..], &mut v[..]],
                stride,
                first: [0; 3],
            };
            for records in records {
                recon.tile_row(frame, references, row, records, &mut target)?;
            }
            recon.save_top(frame, end, &target);
            // SAFETY: passed on to the caller.
            unsafe { filters.superblock_row(frame, start, end, &mut target, Some(writer)) }
        } else {
            let stride = [0, 1, 2].map(|plane| writer.picture().stride(plane));
            let first = [0, 1, 2].map(|plane| writer.first_row(plane));
            let mut target = Target {
                planes: writer.planes(),
                stride,
                first,
            };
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
