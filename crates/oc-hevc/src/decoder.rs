//! HEVC picture decoder (H.265 clauses 7.3 and 8).
//!
//! The decoder reconstructs one coded picture from one or more slice
//! segments, including dependent segments that continue the previous CABAC
//! state.  Tiles are reported as unsupported instead of being decoded
//! incorrectly.

use std::collections::VecDeque;
use std::sync::{mpsc, Arc, Mutex};

use crate::bitreader::{BitReader, Rbsp};
use crate::cabac::{CabacDecoder, ContextModel};
use crate::contexts::*;
use crate::error::{Error, Result};
use crate::frame::{ColMotion, Format, Frame, Pool, StoredMut, Writer};
use crate::intra;
use crate::motion::{self, Motion, RefLists};
use crate::nal::{is_idr, is_irap, is_radl, is_rasl, NalHeader};
use crate::param::{Pps, Sps, Vps};
use crate::deblock;
use crate::simd::Sample;
use crate::picture::{PicInfo, Picture, Plane, SliceParams, PRED_INTRA, PRED_INTER, PRED_PCM, PRED_SKIP};
use crate::residual::{self, SCAN_DIAG, SCAN_HORIZ, SCAN_VERT};
use crate::sao;
use crate::slice::{SliceType};
use crate::slice_header::SliceHeader;
use crate::threads::Workers;
use crate::transform;

/// part_mode values (H.265 table 7-11).
pub const PART_2NX2N: u8 = 0;
pub const PART_2NXN: u8 = 1;
pub const PART_NX2N: u8 = 2;
pub const PART_2NXNU: u8 = 3;
pub const PART_2NXND: u8 = 4;
pub const PART_NLX2N: u8 = 5;
pub const PART_NRX2N: u8 = 6;
pub const PART_NXN: u8 = 7;

/// inter_pred_idc values: a prediction unit uses one or both reference lists.
pub const PRED_L0: u8 = 0;
pub const PRED_L1: u8 = 1;
pub const PRED_BI: u8 = 2;

/// Chroma QP mapping for 4:2:0 (H.265 table 8-10).
const CHROMA_QP_420: [i32; 14] = [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37];

/// Values taken from table 8-3 used by intra chroma prediction.
const INTRA_CHROMA_TABLE: [u8; 4] = [0, 26, 10, 1];

/// H.265 Table 8-3: direction remapping for 4:2:2 chroma.
const MAP_CHROMA_422: [u8; 35] = [
    0, 1, 2, 2, 2, 2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18, 19, 20, 21, 22, 23, 23, 24, 24, 25, 25,
    26, 27, 27, 28, 28, 29, 29, 30, 31,
];

/// Wall clock spent in each stage, accumulated over decoded pictures.
///
/// Four `Instant::now()` calls per picture, so it is cheap enough to leave on
/// in release builds and lets callers report where the time actually goes.
#[derive(Default, Clone, Copy, Debug)]
pub struct Timings {
    /// Entropy decoding, prediction and residual reconstruction.
    pub parse_ns: u64,
    /// Deblocking filter.
    pub deblock_ns: u64,
    /// Sample adaptive offset.
    pub sao_ns: u64,
    /// Bits of slice data read while parsing.  Dividing
    /// `parse_ns` by this separates entropy cost from reconstruction cost.
    pub bits: u64,
}

impl Timings {
    fn add(&mut self, other: Timings) {
        self.parse_ns += other.parse_ns;
        self.deblock_ns += other.deblock_ns;
        self.sao_ns += other.sao_ns;
        self.bits += other.bits;
    }

    pub fn total_ns(&self) -> u64 {
        self.parse_ns + self.deblock_ns + self.sao_ns
    }

    /// Nanoseconds spent per bit of slice data, or zero when nothing was decoded.
    pub fn ns_per_bit(&self) -> f64 {
        if self.bits == 0 {
            0.0
        } else {
            self.parse_ns as f64 / self.bits as f64
        }
    }
}

/// Decoder state that outlives one slice segment.
///
/// A picture may be split over several independent slice segments.  Each
/// segment has its own CABAC engine and context models, but all of them write
/// into the same reconstructed picture and share its SAO parameters.
struct PictureSeed {
    /// The picture as it is before the in-loop filters, with its metadata.
    pic: Picture,
    sao: Vec<sao::SaoInfo>,
    /// Coding tree blocks decoded so far in each row, and the first row that
    /// the in-loop filters have not reached.
    row_ctbs: Vec<usize>,
    next_row: usize,
    /// CABAC probabilities at the end of the last slice segment, needed by
    /// dependent slice segments which continue the same entropy stream.
    models: [ContextModel; NUM_CONTEXTS],
    /// Context models stored after the second coding tree block of the last
    /// row, which the next row starts from under wavefront processing. The
    /// row may belong to another slice segment (9.3.2.4).
    wpp_models: Option<[ContextModel; NUM_CONTEXTS]>,
    /// QP of the last coding unit; a dependent segment predicts from it.
    last_qpy: i32,
    /// First coding tree block address not yet decoded.
    next_addr: usize,
}

/// One slice segment, ready to be decoded.
struct SliceJob {
    rbsp: Rbsp,
    /// The header, with the fields a dependent segment takes from the slice
    /// it continues.
    sh: SliceHeader,
    lists: Arc<RefLists>,
}

/// Buffers that go from picture to picture on the same thread.
#[derive(Default)]
struct Context {
    /// Pictures to decode into.
    spare: Vec<Picture>,
    /// Worker pictures for tiles that are decoded in parallel.
    tiles: Vec<Picture>,
}

/// What a slice segment is that belongs to no picture.
const STRAY_SLICE: Error = Error::Decode("slice segment without a first slice segment");

/// Decodes the slice segments of one picture, on the caller's thread or on
/// one of its own.
struct PictureDecoder {
    sps: Arc<Sps>,
    pps: Arc<Pps>,
    seed: PictureSeed,
    writer: Writer,
    /// Tiles of a picture are only spread over threads when pictures are not.
    parallel_tiles: bool,
}

impl PictureDecoder {
    fn new(
        sps: Arc<Sps>,
        pps: Arc<Pps>,
        poc: i32,
        writer: Writer,
        parallel_tiles: bool,
        context: &mut Context,
    ) -> PictureDecoder {
        let format = format_of(&sps);
        context.spare.retain(|pic| {
            (pic.width, pic.height, pic.chroma_format_idc)
                == (format.width, format.height, format.chroma_format_idc)
        });
        let mut pic = match context.spare.pop() {
            Some(mut pic) => {
                pic.info.reuse();
                pic.infos = [None, None, None];
                pic.slices.clear();
                pic
            }
            None => Picture::new(
                format.width,
                format.height,
                sps.bit_depth_luma,
                sps.chroma_format_idc,
            ),
        };
        // Blocks arrive row by row unless there are tiles or separate planes,
        // and then three rows of them and what the filters still read are
        // enough. A fourth one makes moving them rarer.
        let rows = if pps.tiles_enabled || sps.separate_colour_plane {
            format.height
        } else {
            4 * sps.ctb_size() as usize + 8
        };
        pic.set_window(rows);
        pic.bit_depth = sps.bit_depth_luma;
        pic.bit_depth_chroma = sps.bit_depth_chroma;
        pic.poc = poc;
        pic.constrained_intra = pps.constrained_intra_pred;
        pic.intra_smoothing_disabled = sps.intra_smoothing_disabled;
        let ctbs = (sps.pic_width_in_ctbs() * sps.pic_height_in_ctbs()) as usize;
        let planes = if sps.separate_colour_plane { 3 } else { 1 };
        let seed = PictureSeed {
            pic,
            sao: vec![sao::SaoInfo::default(); planes * ctbs],
            row_ctbs: vec![0; sps.pic_height_in_ctbs() as usize],
            next_row: 0,
            models: [ContextModel::default(); NUM_CONTEXTS],
            wpp_models: None,
            last_qpy: 0,
            next_addr: 0,
        };
        PictureDecoder { sps, pps, seed, writer, parallel_tiles }
    }

    /// Number of coding tree blocks, which is also what `next_addr` is after
    /// the last one.
    fn ctbs(&self) -> usize {
        (self.sps.pic_width_in_ctbs() * self.sps.pic_height_in_ctbs()) as usize
    }

    /// Decodes the next slice segment. After an error the picture is lost.
    fn slice(mut self, job: &SliceJob, context: &mut Context, timings: &mut Timings) -> Result<Self> {
        // Each colour plane of a separate-plane picture starts over.
        let planes = self.seed.pic.infos.iter().flatten().count();
        let next = self.seed.next_addr;
        let restart = next == self.ctbs() && planes < 3 && self.sps.separate_colour_plane;
        let expected = if restart { 0 } else { next };
        let result = if job.sh.segment_address as usize != expected {
            Err(Error::Decode("slice segments are not contiguous"))
        } else {
            decode_slice(
                job,
                &self.sps,
                &self.pps,
                self.seed,
                &mut self.writer,
                self.parallel_tiles.then_some(&mut context.tiles),
                timings,
            )
        };
        match result {
            Ok(seed) => Ok(PictureDecoder { seed, ..self }),
            Err(error) => {
                self.writer.finish(Err(error.clone()));
                Err(error)
            }
        }
    }

    fn is_complete(&self) -> bool {
        self.seed.next_addr == self.ctbs()
            && (!self.sps.separate_colour_plane || self.seed.pic.infos.iter().all(Option::is_some))
    }

    /// Ends the picture, which is an error when slices are missing.
    fn finish(mut self, context: &mut Context, timings: &mut Timings) -> Result<()> {
        let mut result = Ok(());
        if !self.is_complete() {
            result = Err(Error::Decode("picture ended before all of it was decoded"));
        } else if self.sps.separate_colour_plane {
            let started = std::time::Instant::now();
            filter_separate_planes(&mut self.seed, &self.sps, &self.pps, &mut self.writer);
            timings.deblock_ns += started.elapsed().as_nanos() as u64;
        } else if self.seed.next_row != self.seed.row_ctbs.len() {
            result = Err(Error::Decode("coding tree blocks were decoded twice"));
        }
        self.writer.finish(result.clone());
        context.spare.push(self.seed.pic);
        result
    }
}

/// The picture whose slice segments are arriving.
struct Current {
    frame: Arc<Frame>,
    sps: Arc<Sps>,
    pps: Arc<Pps>,
    /// Header of the last independent slice segment, which dependent segments
    /// inherit, and that slice's reference picture lists.
    sh: SliceHeader,
    lists: Arc<RefLists>,
    work: Work,
}

/// Where the current picture is decoded.
enum Work {
    Here(PictureDecoder),
    /// On a worker, which gets the slice segments through a channel. The
    /// picture ends when the channel closes.
    Worker(mpsc::Sender<SliceJob>),
}

/// A picture at its place in output order.
struct Output {
    frame: Arc<Frame>,
    /// False for a picture that is only here for its error to be reported.
    show: bool,
}

#[derive(Default)]
pub struct Decoder {
    vps: Vec<Vps>,
    sps: Vec<Sps>,
    pps: Vec<Pps>,
    /// Pictures marked as used for reference.
    refs: Vec<Arc<Frame>>,
    /// Order count of the previous picture with a temporal id of zero that
    /// other pictures of its layer may refer to (prevTid0Pic, 8.3.1).
    prev_tid0_poc: i32,
    /// Whether the last IRAP picture had NoRaslOutputFlag equal to 1, in which
    /// case its RASL pictures refer to pictures that were never decoded.
    skip_rasl: bool,
    /// Whether a picture of the current coded video sequence was decoded.
    /// False at the start and after an end of sequence NAL unit.
    in_sequence: bool,
    /// Decoded pictures waiting for output, with the number of pictures that
    /// followed each in decoding order (PicLatencyCount, C.5.2.3).
    pending: Vec<(Arc<Frame>, u32)>,
    /// Pictures already due, in output order. One leaves per NAL unit.
    ready: VecDeque<Output>,
    /// Picture whose slice segments are still arriving.
    current: Option<Current>,
    /// Buffers of finished frames, for reuse.
    pool: Arc<Pool>,
    context: Context,
    /// Threads for whole pictures, unless the caller's thread does the work,
    /// and the frames they have not been seen to finish.
    workers: Option<Workers<Context>>,
    in_flight: VecDeque<Arc<Frame>>,
    /// Whether not even tiles may use other threads.
    one_thread: bool,
    /// An error found after the end of the picture returned last.
    noted: Option<Error>,
    /// Stage timings accumulated since the decoder was created. With worker
    /// threads they are complete after [`Decoder::flush`].
    pub timings: Timings,
    worker_timings: Arc<Mutex<Timings>>,
}

impl Decoder {
    /// A decoder that works on the calling thread, except that it decodes the
    /// tiles of a picture in parallel.
    pub fn new() -> Decoder {
        Decoder::default()
    }

    /// A decoder that works on up to `threads` pictures at the same time.
    ///
    /// The pictures and errors are the same as with [`Decoder::new`], but they
    /// come later: an error in slice data is reported when its picture is due
    /// for output, not when the slice arrives. With one thread everything
    /// happens on the calling thread, tiles included.
    pub fn with_threads(threads: usize) -> Decoder {
        let workers = (threads > 1).then(|| Workers::new(threads));
        Decoder { workers, one_thread: threads <= 1, ..Decoder::default() }
    }

    pub fn active_sps(&self) -> Option<&Sps> {
        self.sps.last()
    }

    pub fn active_pps(&self) -> Option<&Pps> {
        self.pps.last()
    }

    /// Decodes one NAL unit and returns the next picture due for output, if
    /// any. Pictures leave in output order, so the one returned is usually not
    /// the one this NAL unit completed; [`Decoder::flush`] returns the rest.
    pub fn decode_nal(&mut self, nal: &[u8]) -> Result<Option<Picture>> {
        let hdr = NalHeader::parse(nal).ok_or(Error::UnexpectedEof)?;
        // Only the base layer is decoded; units of other layers are ignored
        // as clause F.8 asks of a single layer decoder.
        if hdr.nuh_layer_id == 0 {
            match hdr.nal_unit_type {
                32 => {
                    // Nothing in the VPS is needed to decode the base layer,
                    // so one that does not parse is no reason to stop.
                    if let Ok(vps) = Vps::parse_nal(nal) {
                        self.vps.retain(|v| v.id != vps.id);
                        self.vps.push(vps);
                    }
                }
                33 => {
                    let sps = Sps::parse_nal(nal)?;
                    self.sps.retain(|s| s.id != sps.id);
                    self.sps.push(sps);
                }
                34 => {
                    let pps = Pps::parse_nal(nal)?;
                    self.pps.retain(|p| p.id != pps.id);
                    self.pps.push(pps);
                }
                // End of sequence and end of bitstream: the next picture
                // starts a coded video sequence.
                36 | 37 => {
                    self.end_picture();
                    self.in_sequence = false;
                }
                // The other VCL types are reserved and ignored (7.4.2.2).
                0..=9 | 16..=21 => self.decode_vcl(nal, &hdr)?,
                _ => {}
            }
        }
        self.next_output(false)
    }

    /// The next picture in output order. Without `all` it is only waited for
    /// when enough pictures are in flight to keep the threads busy.
    fn next_output(&mut self, all: bool) -> Result<Option<Picture>> {
        if let Some(error) = self.noted.take() {
            return Err(error);
        }
        let backlog = self.workers.as_ref().map_or(0, Workers::count);
        while let Some(front) = self.ready.front() {
            // Without workers only the picture being decoded is unfinished,
            // and waiting for that one here would never end.
            let wait = all || (self.workers.is_some() && self.ready.len() > backlog);
            if !wait && !front.frame.is_finished() {
                break;
            }
            let Output { frame, show } = self.ready.pop_front().expect("the front exists");
            match frame.finish_wait() {
                Ok(()) => {
                    self.noted = frame.take_note();
                    if show {
                        return Ok(Some(take_picture(frame)));
                    }
                    if let Some(error) = self.noted.take() {
                        return Err(error);
                    }
                }
                // Without workers the caller got the error from the slice.
                Err(error) if self.workers.is_some() => return Err(error),
                Err(_) => {}
            }
        }
        Ok(None)
    }

    /// Decodes a sequence of NAL units in decoding order.
    pub fn decode_nals(&mut self, nals: &[&[u8]]) -> Result<Vec<Picture>> {
        let mut out = Vec::new();
        for nal in nals {
            out.extend(self.decode_nal(nal)?);
        }
        for picture in self.flush() {
            out.push(picture?);
        }
        Ok(out)
    }

    /// Decodes a byte stream in Annex B format.
    pub fn decode_annex_b(&mut self, data: &[u8]) -> Result<Vec<Picture>> {
        self.decode_nals(&crate::nal::split_annex_b(data))
    }

    /// Ends the stream: returns every picture still held back, in output
    /// order, with the errors of those that could not be decoded. The pictures
    /// are made one at a time, and those that the caller leaves are dropped.
    pub fn flush(&mut self) -> Flush<'_> {
        // A picture that is not complete by now never will be.
        let unfinished = match self.current.take() {
            Some(current) => self.close(current),
            None => Ok(()),
        };
        self.output_until(0);
        Flush { decoder: self, unfinished: unfinished.err() }
    }

    /// Ends the current picture when the next one begins. Whether it was
    /// complete is known to its decoder alone.
    fn close(&mut self, current: Current) -> Result<()> {
        match current.work {
            Work::Here(decoder) => decoder.finish(&mut self.context, &mut self.timings),
            Work::Worker(_) => {
                self.output_due(&current.sps);
                Ok(())
            }
        }
    }

    /// [`Decoder::close`] where an incomplete picture is not worth an error:
    /// it fails, and so does whatever refers to it.
    fn end_picture(&mut self) {
        if let Some(current) = self.current.take() {
            let _ = self.close(current);
        }
    }

    /// Moves pending pictures to the output queue, smallest picture order
    /// count first, until at most `keep` are left ("bumping", C.5.2.4).
    fn output_until(&mut self, keep: usize) {
        while self.pending.len() > keep {
            let next = (0..self.pending.len())
                .min_by_key(|&i| self.pending[i].0.poc)
                .expect("the list is not empty");
            let (frame, _) = self.pending.swap_remove(next);
            self.ready.push_back(Output { frame, show: true });
        }
    }

    /// Bumps while the limits the SPS sets on reordering and latency are
    /// exceeded.
    fn output_due(&mut self, sps: &Sps) {
        let reorder = sps.max_num_reorder.last().map_or(0, |&n| n as usize);
        self.output_until(reorder);
        let limit = match sps.max_latency_plus1.last() {
            Some(&n) if n != 0 => reorder as u64 + n as u64 - 1,
            _ => return,
        };
        while self.pending.iter().any(|&(_, latency)| latency as u64 >= limit) {
            self.output_until(self.pending.len() - 1);
        }
    }

    /// Everything that happens to the decoded picture buffer when the first
    /// slice segment of a picture arrives: order count (8.3.1), reference
    /// picture set (8.3.2) and output of earlier pictures (C.5.2.2).
    fn start_picture(&mut self, hdr: &NalHeader, sh: &SliceHeader, sps: &Sps) -> i32 {
        let nal_type = hdr.nal_unit_type;
        let starts_sequence =
            is_irap(nal_type) && (!self.in_sequence || is_idr(nal_type) || crate::nal::is_bla(nal_type));
        let first_picture = !self.in_sequence && self.refs.is_empty() && self.pending.is_empty();
        if is_irap(nal_type) {
            self.skip_rasl = starts_sequence;
        }
        let poc = self.compute_poc(hdr, sh, sps, starts_sequence || !self.in_sequence);
        self.in_sequence = true;
        if starts_sequence {
            self.refs.clear();
            if !first_picture && (crate::nal::is_cra(nal_type) || sh.no_output_of_prior_pics) {
                self.pending.clear();
            }
            self.output_until(0);
        } else {
            let keep = reference_set(sh, sps, poc);
            // The format only changes with a new sequence. References in
            // another one, which a damaged stream can lead to, are unusable.
            let format = format_of(sps);
            self.refs.retain(|pic| {
                pic.format == format && keep.iter().any(|entry| entry.matches(pic.poc))
            });
            self.output_due(sps);
            // The buffer also has to have room for the new picture.
            let capacity = sps.max_dec_pic_buffering.last().map_or(1, |&n| n.max(1) as usize);
            while !self.pending.is_empty() && self.stored_pictures() >= capacity {
                self.output_until(self.pending.len() - 1);
            }
        }
        poc
    }

    /// Number of pictures held for reference, output or both.
    fn stored_pictures(&self) -> usize {
        let output_only = |pic: &Arc<Frame>| !self.refs.iter().any(|held| Arc::ptr_eq(held, pic));
        self.refs.len() + self.pending.iter().filter(|(pic, _)| output_only(pic)).count()
    }

    fn decode_vcl(&mut self, nal: &[u8], hdr: &NalHeader) -> Result<()> {
        // RASL pictures of an IRAP picture that starts a sequence refer to
        // pictures before it and are neither decoded nor output (8.3.3).
        if is_rasl(hdr.nal_unit_type) && self.skip_rasl {
            return Ok(());
        }
        let rbsp = Rbsp::new(nal);
        let (first, pps_id) = peek_pps_id(&rbsp.data, hdr)?;
        if first {
            // That the last picture is not complete does not stop this one.
            let closed = match self.current.take() {
                Some(current) => self.close(current),
                None => Ok(()),
            };
            self.first_slice(rbsp, hdr, pps_id)?;
            return closed;
        }
        // Taken out, so that an error drops the damaged picture and decoding
        // can resume with the next one.
        let mut current = self
            .current
            .take()
            .ok_or(STRAY_SLICE)?;
        // A picture keeps the parameter sets it started with, even if others
        // with the same ids have arrived since.
        if pps_id != current.pps.id {
            return Err(Error::InvalidParameterSet("parameter set changed inside a picture"));
        }
        let (sps, pps) = (&current.sps, &current.pps);
        let ctbs = sps.pic_width_in_ctbs() * sps.pic_height_in_ctbs();
        let sh = SliceHeader::parse_rbsp(&rbsp.data, sps, pps, ctbs)?;
        if sh.dependent {
            // Every field but the address and the entry points is that of the
            // slice the segment continues.
            current.sh = SliceHeader {
                first_slice_segment: false,
                dependent: true,
                segment_address: sh.segment_address,
                header_byte_offset: sh.header_byte_offset,
                num_entry_point_offsets: sh.num_entry_point_offsets,
                entry_point_offsets: sh.entry_point_offsets,
                ..current.sh
            };
        } else {
            // The picture is among the reference pictures already, but not
            // for itself.
            let own = &current.frame;
            let others = other_frames(&self.refs, own);
            current.lists = Arc::new(build_ref_lists(&others, &sh, sps, own.poc));
            current.sh = sh;
        }
        self.decode_slice_of(current, rbsp)
    }

    /// Starts a picture with its first slice segment.
    fn first_slice(&mut self, rbsp: Rbsp, hdr: &NalHeader, pps_id: u32) -> Result<()> {
        let pps = self.pps.iter().find(|p| p.id == pps_id);
        let pps = pps.ok_or(Error::InvalidParameterSet("missing pps"))?;
        let sps = self.sps.iter().find(|s| s.id == pps.sps_id);
        let sps = Arc::new(sps.cloned().ok_or(Error::InvalidParameterSet("missing sps"))?);
        let pps = Arc::new(pps.activate(&sps)?);
        let ctbs = sps.pic_width_in_ctbs() * sps.pic_height_in_ctbs();
        let sh = SliceHeader::parse_rbsp(&rbsp.data, &sps, &pps, ctbs)?;
        if sh.segment_address != 0 {
            return Err(Error::Decode("first slice segment does not start at ctb 0"));
        }
        let poc = self.start_picture(hdr, &sh, &sps);
        let lists = Arc::new(build_ref_lists(&self.refs, &sh, &sps, poc));

        // From here on the picture counts for reference and output (C.5.2.3).
        let (left, top) = sps.crop_origin();
        let (width, height) = sps.crop_window();
        let window = [left, top, width, height].map(|v| v as usize);
        let frame = Arc::new(Frame::new(format_of(&sps), poc, window, sps.log2_ctb, &self.pool));
        let writer = Writer::new(&frame);
        self.refs.push(Arc::clone(&frame));
        if sh.pic_output_flag {
            for (_, latency) in &mut self.pending {
                *latency += 1;
            }
            self.pending.push((Arc::clone(&frame), 0));
        } else {
            self.ready.push_back(Output { frame: Arc::clone(&frame), show: false });
        }
        let work = self.start_work(&frame, &sps, &pps, poc, writer);
        self.decode_slice_of(Current { frame, sps, pps, sh, lists, work }, rbsp)
    }

    /// Finds a thread for a new picture.
    fn start_work(
        &mut self,
        frame: &Arc<Frame>,
        sps: &Arc<Sps>,
        pps: &Arc<Pps>,
        poc: i32,
        writer: Writer,
    ) -> Work {
        let (sps, pps) = (Arc::clone(sps), Arc::clone(pps));
        let Some(workers) = &self.workers else {
            let tiles = !self.one_thread;
            return Work::Here(PictureDecoder::new(sps, pps, poc, writer, tiles, &mut self.context));
        };
        // One picture per thread at a time: more would only take memory. All
        // but the new one have their slices, so waiting for the oldest ends.
        while self.in_flight.front().is_some_and(|frame| frame.is_finished()) {
            self.in_flight.pop_front();
        }
        if self.in_flight.len() >= workers.count() {
            if let Some(oldest) = self.in_flight.pop_front() {
                let _ = oldest.finish_wait();
            }
        }
        self.in_flight.push_back(Arc::clone(frame));
        let (sender, slices) = mpsc::channel::<SliceJob>();
        let total = Arc::clone(&self.worker_timings);
        workers.run(move |context| {
            let mut timings = Timings::default();
            let mut decoder = Some(PictureDecoder::new(sps, pps, poc, writer, false, context));
            for job in slices {
                decoder = match decoder {
                    // The start of the next picture is missing, which is no
                    // fault of this one.
                    Some(d) if d.is_complete() => {
                        d.writer.note(STRAY_SLICE);
                        Some(d)
                    }
                    // After an error the rest of the slices is of no use.
                    decoder => decoder.and_then(|d| d.slice(&job, context, &mut timings).ok()),
                };
            }
            if let Some(decoder) = decoder {
                let _ = decoder.finish(context, &mut timings);
            }
            total.lock().unwrap_or_else(|e| e.into_inner()).add(timings);
        });
        Work::Worker(sender)
    }

    /// Decodes a slice segment of the current picture, whose header is in
    /// `current.sh`, or sends it to the thread that does.
    fn decode_slice_of(&mut self, current: Current, rbsp: Rbsp) -> Result<()> {
        let job = SliceJob { rbsp, sh: current.sh.clone(), lists: Arc::clone(&current.lists) };
        let Current { frame, sps, pps, sh, lists, work } = current;
        let work = match work {
            Work::Here(decoder) => {
                let decoder = decoder.slice(&job, &mut self.context, &mut self.timings)?;
                if decoder.is_complete() {
                    let result = decoder.finish(&mut self.context, &mut self.timings);
                    self.output_due(&sps);
                    return result;
                }
                Work::Here(decoder)
            }
            Work::Worker(sender) => {
                // The receiver lives as long as the sender, so this only fails
                // after a panic, which the frame reports.
                let _ = sender.send(job);
                Work::Worker(sender)
            }
        };
        self.current = Some(Current { frame, sps, pps, sh, lists, work });
        Ok(())
    }

    /// Picture order count (8.3.1). `reset` starts over from the low bits.
    fn compute_poc(&mut self, hdr: &NalHeader, sh: &SliceHeader, sps: &Sps, reset: bool) -> i32 {
        let max_lsb = 1i32 << sps.log2_max_poc_lsb;
        let lsb = sh.poc_lsb as i32;
        let poc = if reset {
            lsb
        } else {
            let prev_lsb = self.prev_tid0_poc & (max_lsb - 1);
            let prev_msb = self.prev_tid0_poc - prev_lsb;
            let msb = if lsb < prev_lsb && prev_lsb - lsb >= max_lsb / 2 {
                prev_msb.wrapping_add(max_lsb)
            } else if lsb > prev_lsb && lsb - prev_lsb > max_lsb / 2 {
                prev_msb.wrapping_sub(max_lsb)
            } else {
                prev_msb
            };
            msb.wrapping_add(lsb)
        };
        // Sub-layer non-reference pictures have an even type below 16.
        let nal_type = hdr.nal_unit_type;
        let non_reference = nal_type < 16 && nal_type % 2 == 0;
        if hdr.temporal_id() == 0 && !is_rasl(nal_type) && !is_radl(nal_type) && !non_reference {
            self.prev_tid0_poc = poc;
        }
        poc
    }
}

/// The last pictures of a stream, returned by [`Decoder::flush`].
pub struct Flush<'a> {
    decoder: &'a mut Decoder,
    unfinished: Option<Error>,
}

impl Iterator for Flush<'_> {
    type Item = Result<Picture>;

    fn next(&mut self) -> Option<Self::Item> {
        let next = self.decoder.next_output(true).transpose();
        next.or_else(|| self.unfinished.take().map(Err))
    }
}

impl Drop for Flush<'_> {
    fn drop(&mut self) {
        self.decoder.ready.clear();
        self.decoder.noted = None;
        self.decoder.in_flight.clear();
        let mut done = self.decoder.worker_timings.lock().unwrap_or_else(|e| e.into_inner());
        self.decoder.timings.add(std::mem::take(&mut done));
    }
}

/// Size and format of the pictures of a sequence.
fn format_of(sps: &Sps) -> Format {
    Format {
        width: sps.width as usize,
        height: sps.height as usize,
        bit_depth: [sps.bit_depth_luma, sps.bit_depth_chroma],
        chroma_format_idc: sps.chroma_format_idc,
    }
}

/// A frame as the caller gets it: its own buffers when nothing refers to it
/// any more, or else a copy.
fn take_picture(frame: Arc<Frame>) -> Picture {
    let Format { width, height, bit_depth, chroma_format_idc } = frame.format;
    let (poc, [_, _, visible_width, visible_height]) = (frame.poc, frame.window);
    let [y, u, v] = frame.into_planes();
    let (sub_w, sub_h) = Picture::subsampling(chroma_format_idc);
    Picture {
        width,
        height,
        visible_width,
        visible_height,
        bit_depth: bit_depth[0],
        bit_depth_chroma: bit_depth[1],
        chroma_format_idc,
        sub_w,
        sub_h,
        y,
        u,
        v,
        info: PicInfo::empty(),
        infos: [None, None, None],
        poc,
        slices: Vec::new(),
        first_row: 0,
        constrained_intra: false,
        intra_smoothing_disabled: false,
    }
}

/// Which of the lists of 8.3.2 an entry of the reference picture set is in.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SetPart {
    /// Short term, before the current picture in output order.
    Before,
    /// Short term, after it.
    After,
    Long,
}

/// One picture the reference picture set names.
struct SetEntry {
    poc: i32,
    /// The bits of the order count that identify the picture.
    mask: i32,
    part: SetPart,
    /// Whether the current picture itself refers to it, or only later ones.
    used: bool,
}

impl SetEntry {
    fn matches(&self, poc: i32) -> bool {
        (poc ^ self.poc) & self.mask == 0
    }
}

/// The reference pictures without the one that is being decoded.
fn other_frames(refs: &[Arc<Frame>], own: &Arc<Frame>) -> Vec<Arc<Frame>> {
    refs.iter().filter(|frame| !Arc::ptr_eq(frame, own)).cloned().collect()
}

/// Builds the reference picture lists of the slice (H.265 8.3.4).
fn build_ref_lists(refs: &[Arc<Frame>], sh: &SliceHeader, sps: &Sps, poc: i32) -> RefLists {
    let mut lists = RefLists::default();
    if sh.slice_type == SliceType::I {
        return lists;
    }
    // RefPicSetStCurrBefore, StCurrAfter and LtCurr, in that order.
    let set = reference_set(sh, sps, poc);
    let of = |part: SetPart| set.iter().filter(move |entry| entry.used && entry.part == part);
    let orders = [
        [SetPart::Before, SetPart::After, SetPart::Long],
        [SetPart::After, SetPart::Before, SetPart::Long],
    ];
    let sizes = [sh.num_ref_idx_l0 as usize, sh.num_ref_idx_l1 as usize];
    let changes = [&sh.list_modification_l0, &sh.list_modification_l1];
    let count = if sh.slice_type == SliceType::B { 2 } else { 1 };
    for l in 0..count {
        let candidates: Vec<&SetEntry> = orders[l].iter().flat_map(|&part| of(part)).collect();
        if candidates.is_empty() {
            continue;
        }
        for i in 0..sizes[l] {
            let at = changes[l].get(i).map_or(i, |&entry| entry as usize);
            let entry = candidates[at % candidates.len()];
            let index = refs.iter().rposition(|pic| entry.matches(pic.poc));
            // A long term entry may name only the low bits of the order
            // count; what counts from here on is that of the picture.
            let frame = index.map(|index| Arc::clone(&refs[index]));
            lists.poc[l].push(frame.as_ref().map_or(entry.poc, |frame| frame.poc));
            lists.long_term[l].push(entry.part == SetPart::Long);
            lists.frames[l].push(frame);
        }
    }
    let l = (sh.slice_type == SliceType::B && !sh.collocated_from_l0) as usize;
    lists.collocated =
        lists.frames[l].get(sh.collocated_ref_idx as usize).cloned().flatten();
    lists
}

/// The reference picture set of the current picture (8.3.2).
fn reference_set(sh: &SliceHeader, sps: &Sps, poc: i32) -> Vec<SetEntry> {
    let mut set = Vec::new();
    if let Some(rps) = &sh.short_term_rps {
        let mut add = |count: u32, deltas: &[i32], used: &[bool], part: SetPart, sign: i32| {
            for i in 0..count as usize {
                set.push(SetEntry {
                    poc: poc.wrapping_add(sign * deltas.get(i).copied().unwrap_or(0)),
                    mask: -1,
                    part,
                    used: used.get(i).copied().unwrap_or(false),
                });
            }
        };
        add(rps.num_negative_pics, &rps.delta_poc_s0, &rps.used_s0, SetPart::Before, -1);
        add(rps.num_positive_pics, &rps.delta_poc_s1, &rps.used_s1, SetPart::After, 1);
    }
    let max_lsb = 1i32 << sps.log2_max_poc_lsb;
    for lt in &sh.long_term_refs {
        let lsb = lt.poc_lsb as i32;
        let (poc, mask) = if lt.msb_present {
            // pocLt (8-5) counts the cycles back from the current picture.
            let cycles = (lt.delta_poc_msb_cycle as i32).wrapping_mul(max_lsb);
            let base = poc.wrapping_sub(sh.poc_lsb as i32);
            (base.wrapping_sub(cycles).wrapping_add(lsb), -1)
        } else {
            (lsb, max_lsb - 1)
        };
        set.push(SetEntry { poc, mask, part: SetPart::Long, used: lt.used });
    }
    set
}

/// The matrixId of a transform block (Table 7-4). The 32x32 lists use the same
/// numbering: only 0 and 3 are transmitted, the chroma ones are derived.
fn scaling_matrix_id(cidx: usize, intra: bool) -> usize {
    cidx + if intra { 0 } else { 3 }
}

/// first_slice_segment_in_pic_flag and slice_pic_parameter_set_id, which have
/// to be known before the rest of the header can be read.
fn peek_pps_id(rbsp: &[u8], hdr: &NalHeader) -> Result<(bool, u32)> {
    if rbsp.len() < 3 {
        return Err(Error::UnexpectedEof);
    }
    let mut r = BitReader::new(&rbsp[2..]);
    let first = r.flag()?;
    if is_irap(hdr.nal_unit_type) {
        r.bit()?;
    }
    Ok((first, r.ue()?))
}

fn decode_slice(
    job: &SliceJob,
    sps: &Sps,
    pps: &Pps,
    seed: PictureSeed,
    writer: &mut Writer,
    tile_pictures: Option<&mut Vec<Picture>>,
    timings: &mut Timings,
) -> Result<PictureSeed> {
    let started = std::time::Instant::now();
    let SliceJob { rbsp: unescaped, sh, lists } = job;
    let rbsp = &unescaped.data;
    let slice_qp = 26 + pps.init_qp_minus26 + sh.slice_qp_delta;
    // Monochrome pictures decode through the luma-only paths below
    // (mono_slice() covers both 4:0:0 and separate-plane slices).

    let init_type = match sh.slice_type {
        SliceType::I => 0,
        SliceType::P => {
            if sh.cabac_init_flag {
                2
            } else {
                1
            }
        }
        SliceType::B => {
            if sh.cabac_init_flag {
                1
            } else {
                2
            }
        }
    };
    if sh.header_byte_offset >= rbsp.len() {
        return Err(Error::UnexpectedEof);
    }
    let ctb = sps.ctb_size() as usize;
    let wctb = sps.pic_width_in_ctbs() as usize;
    let hctb = sps.pic_height_in_ctbs() as usize;
    let n = wctb * hctb;
    // Every slice segment writes into the same picture. What a dependent one
    // also continues are the context models and the QP prediction.
    let PictureSeed {
        mut pic,
        sao: sao_buf,
        mut row_ctbs,
        mut next_row,
        models,
        mut wpp_models,
        last_qpy,
        next_addr: _,
    } = seed;
    let fresh_picture = pic.slices.is_empty();
    let filter = Filter::new(sps, pps);
    if !sh.dependent {
        pic.slices.push(SliceParams {
            ref_poc: lists.poc.clone(),
            lt_ref: lists.long_term.clone(),
            deblock: !sh.deblocking_disabled,
            beta_offset: sh.beta_offset_div2 * 2,
            tc_offset: sh.tc_offset_div2 * 2,
            filter_across: sh.loop_filter_across_slices,
        });
    }
    let slice_id = pic.slices.len() as u32 - 1;
    // Separate colour planes decode against their own PicInfo snapshot.
    if sps.separate_colour_plane {
        let plane = sh.colour_plane_id as usize;
        if plane > 2 {
            return Err(Error::Decode("colour_plane_id out of range"));
        }
        pic.info = pic.infos[plane]
            .take()
            .unwrap_or_else(|| PicInfo::new(pic.width, pic.height));
    }
    let models = if sh.dependent { models } else { init_contexts(init_type, slice_qp) };
    let (column_bd, row_bd) = if pps.tiles_enabled {
        pps.tile_layout(wctb as u32, sps.pic_height_in_ctbs())
    } else {
        (Vec::new(), Vec::new())
    };
    let mut d = Dec::new(
        sps,
        pps,
        sh,
        lists,
        slice_qp,
        pic,
        sao_buf,
        models,
        CabacDecoder::new(&rbsp[sh.header_byte_offset..])?,
    );
    if sh.dependent {
        // Not the first quantization group of its slice (8.6.1).
        d.first_qp_group = false;
        d.qg_qp = last_qpy;
        d.qp_y = last_qpy;
    }
    // Tiles, and the coding tree block rows of a tile under wavefront
    // processing, are separate CABAC substreams (9.3.1). `substreams` lists
    // where each one of this segment starts in the RBSP. The entry points
    // count bytes of the NAL unit, emulation prevention included (7.4.7.1),
    // and only from the first byte of the slice data.
    let wpp = pps.entropy_coding_sync_enabled;
    let ntiles = column_bd.len() * row_bd.len();
    let mut substreams: Vec<usize> = vec![sh.header_byte_offset];
    if !sh.entry_point_offsets.is_empty() {
        let mut at = unescaped.to_nal(sh.header_byte_offset);
        for &offset in &sh.entry_point_offsets {
            at = at.saturating_add(offset as usize).saturating_add(1);
            let start = unescaped.from_nal(at);
            if start >= rbsp.len() {
                return Err(Error::Cabac("entry point outside the slice data"));
            }
            substreams.push(start);
        }
    }
    let trace_ctu = crate::trace::enabled("OC_CTU");
    // Tiles change the order in which coding tree blocks are visited and make
    // samples from another tile unavailable for prediction (H.265 6.5.2 and
    // 8.4.2). `tile_order` lists the addresses in tile scan order; without
    // tiles it is the identity over the picture.
    let mut tile_order: Vec<usize> = Vec::new();
    if pps.tiles_enabled {
        for ty in 0..row_bd.len() {
            for tx in 0..column_bd.len() {
                let base = pps.tile_origin(wctb as u32, &column_bd, &row_bd, tx as u32, ty as u32) as usize;
                let w = column_bd[tx] as usize;
                let h = row_bd[ty] as usize;
                for i in 0..h {
                    for j in 0..w {
                        tile_order.push(base + i * wctb + j);
                    }
                }
            }
        }
    } else {
        tile_order.extend(0..n);
    }
    // The segment starts at slice_segment_address and continues in tile scan
    // order until end_of_slice_segment_flag says it ends.
    let tiles_across = column_bd.len().max(1);
    let start = tile_order
        .iter()
        .position(|&addr| addr == sh.segment_address as usize)
        .ok_or(Error::Decode("slice_segment_address is outside the picture"))?;
    let tile_order = tile_order.split_off(start);
    let mut next_addr = n;
    // Tiles are independent entropy streams and prediction never crosses a
    // tile boundary (H.265 6.4.1, 8.4.2, 9.3.1), so when a slice segment
    // covers the whole picture with tiles but without wavefronts, the tiles
    // decode concurrently.  Tile 0 runs on the calling thread and writes
    // straight into the picture; the other tiles write into reusable worker
    // pictures whose tile rectangles are stitched back after the join.
    let par = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1);
    if pps.tiles_enabled
        && !wpp
        && !sps.separate_colour_plane
        && fresh_picture
        && ntiles > 1
        && par > 1
        && tile_order.len() == n
        && substreams.len() == ntiles
        && tile_pictures.is_some()
    {
        let scratch = tile_pictures.expect("checked above");
        let mut jobs: Vec<TileJob> = Vec::with_capacity(ntiles);
        for t in 0..ntiles {
            let tx = t % tiles_across;
            let ty = t / tiles_across;
            let x_ctb: usize = column_bd[..tx].iter().map(|&w| w as usize).sum();
            let y_ctb: usize = row_bd[..ty].iter().map(|&h| h as usize).sum();
            let start = substreams[t];
            jobs.push(TileJob {
                tile: t,
                x_ctb,
                y_ctb,
                w_ctb: column_bd[tx] as usize,
                h_ctb: row_bd[ty] as usize,
                start,
            });
        }
        let worker_count = (par - 1).min(jobs.len() - 1);
        // Pictures kept from before a change of the SPS do not fit.
        scratch.retain(|p| {
            (p.width, p.height, p.bit_depth, p.chroma_format_idc)
                == (d.pic.width, d.pic.height, d.pic.bit_depth, d.pic.chroma_format_idc)
        });
        while scratch.len() < worker_count {
            scratch.push(Picture::new(
                d.pic.width,
                d.pic.height,
                sps.bit_depth_luma,
                sps.chroma_format_idc,
            ));
        }
        // Contiguous ranges of jobs[1..] handed to each worker.
        let mut chunks: Vec<(usize, usize)> = Vec::with_capacity(worker_count);
        for w in 0..worker_count {
            let a = 1 + w * (jobs.len() - 1) / worker_count;
            let b = 1 + (w + 1) * (jobs.len() - 1) / worker_count;
            chunks.push((a, b));
        }
        let mut worker_pics: Vec<Option<Picture>> =
            scratch.drain(..worker_count).map(Some).collect();
        // Every picture plane is fully reconstructed when the coded size is
        // an exact multiple of the coding tree block, so worker planes only
        // need clearing for edge-clipped geometries.
        let exact_grid = d.pic.width == wctb * ctb
            && d.pic.height == sps.pic_height_in_ctbs() as usize * ctb;
        for (w, (a, b)) in chunks.iter().enumerate() {
            let wp = worker_pics[w].as_mut().unwrap();
            wp.poc = d.pic.poc;
            wp.bit_depth_chroma = d.pic.bit_depth_chroma;
            wp.constrained_intra = d.pic.constrained_intra;
            wp.intra_smoothing_disabled = d.pic.intra_smoothing_disabled;
            // Cells outside this worker's tiles still describe an earlier
            // picture, whose tiles may have been laid out differently. No
            // slice owns them, so they are never available.
            wp.info.slice_id.fill(u32::MAX);
            wp.visible_width = d.pic.visible_width;
            wp.visible_height = d.pic.visible_height;
            wp.info.reuse();
            for job in &jobs[*a..*b] {
                let x0 = (job.x_ctb * ctb / 4).min(wp.info.width4);
                let y0 = (job.y_ctb * ctb / 4).min(wp.info.height4);
                let x1 = ((job.x_ctb + job.w_ctb) * ctb / 4).min(wp.info.width4);
                let y1 = ((job.y_ctb + job.h_ctb) * ctb / 4).min(wp.info.height4);
                wp.info.reset_rect(x0, y0, x1, y1);
                if !exact_grid {
                    clear_tile(wp, job, ctb);
                }
            }
        }
        let (tile0_res, results) = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (w, (a, b)) in chunks.iter().enumerate() {
                let wp = worker_pics[w].take().unwrap();
                let jobs_slice = &jobs[*a..*b];
                let rbsp_ref: &[u8] = &rbsp;
                handles.push(scope.spawn(move || -> Result<TileChunkResult> {
                    let sao_local = vec![sao::SaoInfo::default(); n];
                    let first = &jobs_slice[0];
                    let mut wd = Dec::new(
                        sps,
                        pps,
                        sh,
                        lists,
                        slice_qp,
                        wp,
                        sao_local,
                        init_contexts(init_type, slice_qp),
                        CabacDecoder::new(&rbsp_ref[first.start.min(rbsp_ref.len() - 1)..])?,
                    );
                    let mut bits = 0usize;
                    let mut ended = None;
                    for (k, job) in jobs_slice.iter().enumerate() {
                        if k > 0 {
                            wd.begin_tile(rbsp_ref, job.start, init_type, slice_qp)?;
                        }
                        let end = decode_tile(&mut wd, job, wctb, ctb, slice_id)?;
                        bits += wd.cabac.bit_position();
                        if let Some((row, col)) = end {
                            ended = Some((job.tile, row, col));
                            break;
                        }
                    }
                    Ok(TileChunkResult {
                        pic: wd.pic,
                        sao: wd.sao,
                        bits,
                        ended,
                        models: wd.models,
                    })
                }));
            }
            let tile0_res = decode_tile(&mut d, &jobs[0], wctb, ctb, slice_id);
            let mut results = Vec::with_capacity(handles.len());
            for h in handles {
                results.push(match h.join() {
                    Ok(r) => r,
                    Err(_) => Err(Error::Decode("tile decode worker panicked")),
                });
            }
            (tile0_res, results)
        });
        let (ended0, mut total_bits) = match tile0_res {
            Ok(ended) => (ended.map(|(r, c)| (0usize, r, c)), d.cabac.bit_position()),
            Err(e) => return Err(e),
        };
        let mut ended = ended0;
        let mut ended_models = if ended.is_some() { Some(d.models) } else { None };
        for (w, res) in results.into_iter().enumerate() {
            let res = res?;
            let (a, b) = chunks[w];
            for job in &jobs[a..b] {
                merge_tile(&mut d.pic, &res.pic, job, ctb);
                for row in 0..job.h_ctb {
                    for col in 0..job.w_ctb {
                        let addr = (job.y_ctb + row) * wctb + (job.x_ctb + col);
                        d.sao[addr] = res.sao[addr];
                    }
                }
            }
            if let Some(e) = res.ended {
                if ended.map_or(true, |(t, _, _)| e.0 < t) {
                    ended = Some(e);
                    ended_models = Some(res.models);
                }
            }
            total_bits += res.bits;
            scratch.push(res.pic);
        }
        if let Some(models) = ended_models {
            d.models = models;
        }
        // Position of the first coding tree block after the segment, in tile
        // scan order.
        let mut next_addr = n;
        if let Some((t, row, col)) = ended {
            let job = &jobs[t];
            if col + 1 < job.w_ctb {
                next_addr = (job.y_ctb + row) * wctb + (job.x_ctb + col + 1);
            } else if row + 1 < job.h_ctb {
                next_addr = (job.y_ctb + row + 1) * wctb + job.x_ctb;
            } else if t + 1 < jobs.len() {
                next_addr = jobs[t + 1].y_ctb * wctb + jobs[t + 1].x_ctb;
            }
        }
        let parsed = started.elapsed();
        // A picture that ends early leaves its last rows unfiltered; the
        // slices that follow complete them.
        for row in 0..hctb {
            row_ctbs[row] = (0..wctb).filter(|&col| d.owns(col * ctb, row * ctb)).count();
        }
        while ready_to_filter(&row_ctbs, next_row, wctb) {
            filter.row(&mut d.pic, None, &d.sao, next_row, writer);
            next_row += 1;
        }
        timings.add(Timings {
            parse_ns: parsed.as_nanos() as u64,
            deblock_ns: (started.elapsed() - parsed).as_nanos() as u64,
            bits: total_bits as u64,
            ..Timings::default()
        });
        return Ok(PictureSeed {
                pic: d.pic,
                sao: d.sao,
                row_ctbs,
                next_row,
                models: d.models,
                wpp_models,
                last_qpy: d.qp_y,
                next_addr,
        });
    }
    // Tiles and wavefront rows each start a fresh CabacDecoder; bits read
    // before the replacement still count towards the picture's total.
    let mut prev_bits = 0usize;
    let mut substream = 0usize;
    let tile_at = |addr: usize| pps.tile_of(wctb as u32, &column_bd, &row_bd, addr as u32);
    for (idx, &addr) in tile_order.iter().enumerate() {
        let (cx, cy) = (addr % wctb, addr / wctb);
        let (x, y) = (cx * ctb, cy * ctb);
        // Mark the CTB before decoding it so neighbours decoded later can
        // tell whether they belong to this slice.
        let tile_id = tile_at(addr);
        d.pic.info.set_owner(x, y, ctb, slice_id, tile_id);
        if cx == 0 {
            // The filters still need the row they reach next, and some lines
            // above it. Prediction asks whether the row below is available.
            let keep = (next_row * ctb).saturating_sub(8);
            d.pic.slide_window(keep.max(d.pic.first_row), (y + 2 * ctb).min(d.pic.height));
        }
        // `row_start`: first block of a row of its tile. In tile scan order
        // the block before it lies in another row or another tile.
        let new_tile = idx > 0 && tile_id != tile_at(tile_order[idx - 1]);
        let tile_x0: usize =
            column_bd.iter().take(tile_id as usize % tiles_across).map(|&w| w as usize).sum();
        let row_start = cx == tile_x0;
        if idx > 0 && (new_tile || (wpp && row_start)) {
            // Even an empty substream leaves a one bit and its alignment.
            if d.terminate() == 0 {
                return Err(Error::Cabac("missing end_of_subset_one_bit"));
            }
            substream += 1;
            let start = *substreams.get(substream).ok_or(Error::Cabac("missing entry point"))?;
            prev_bits += d.cabac.bit_position();
            d.cabac = CabacDecoder::new(&rbsp[start..])?;
        }
        let tile_y0: usize =
            row_bd.iter().take(tile_id as usize / tiles_across).map(|&h| h as usize).sum();
        if row_start && cy == tile_y0 && (idx == 0 || new_tile) {
            // The first block of a tile always starts from the tables.
            d.start_substream(init_contexts(init_type, slice_qp));
        } else if wpp && row_start {
            // The models stored after the second block of the row above, if
            // the block above and to the right of this one is available, and
            // the tables otherwise (9.3.1).
            let synced = wpp_models.filter(|_| {
                (cx + 1) * ctb < d.width() && cy > 0 && d.same_slice(x, y, x + ctb, y - ctb)
            });
            d.start_substream(synced.unwrap_or_else(|| init_contexts(init_type, slice_qp)));
        }
        if trace_ctu {
            eprintln!("ctu {} ({},{}) bit {} byte {}", addr, x, y, d.cabac.bit_position(), d.cabac.byte_position());
        }
        if sh.sao_luma || sh.sao_chroma {
            d.read_sao(addr)?;
        }
        d.coding_quadtree(x, y, sps.log2_ctb)?;
        if wpp && cx == tile_x0 + 1 {
            wpp_models = Some(d.models);
        }
        let end = d.terminate();
        if trace_ctu {
            eprintln!("  end_of_slice {} bit {}", end, d.cabac.bit_position());
        }
        next_addr = tile_order.get(idx + 1).copied().unwrap_or(n);
        row_ctbs[cy] += 1;
        if !sps.separate_colour_plane {
            while ready_to_filter(&row_ctbs, next_row, wctb) {
                filter.row(&mut d.pic, None, &d.sao, next_row, writer);
                next_row += 1;
            }
        }
        if end != 0 {
            break;
        }
    }
    if crate::trace::enabled("OC_CTU") {
        let total = rbsp.len() * 8;
        let used = sh.header_byte_offset * 8 + d.cabac.bit_position();
        eprintln!("cabac end bit {} rbsp bits {} trailing {:?}", used, total, &rbsp[sh.header_byte_offset..]);
    }
    timings.add(Timings {
        parse_ns: started.elapsed().as_nanos() as u64,
        bits: prev_bits as u64 + d.cabac.bit_position() as u64,
        ..Timings::default()
    });
    if sps.separate_colour_plane {
        let plane = sh.colour_plane_id as usize;
        let (w, h) = (d.pic.width, d.pic.height);
        d.pic.infos[plane] = Some(std::mem::replace(&mut d.pic.info, PicInfo::new(w, h)));
    }
    Ok(PictureSeed {
            pic: d.pic,
            sao: d.sao,
            row_ctbs,
            next_row,
            models: d.models,
            wpp_models,
            last_qpy: d.qp_y,
            next_addr,
    })
}

/// Whether the in-loop filters may change row `row`: it is decoded, and so is
/// the one below, whose intra prediction reads the unfiltered samples.
fn ready_to_filter(row_ctbs: &[usize], row: usize, wctb: usize) -> bool {
    row < row_ctbs.len() && row_ctbs[row..].iter().take(2).all(|&ctbs| ctbs == wctb)
}

/// The in-loop filters of a picture, one coding tree block row at a time.
struct Filter {
    deblock: deblock::Params,
    log2_ctb: u32,
    sao: bool,
}

impl Filter {
    fn new(sps: &Sps, pps: &Pps) -> Filter {
        let (sub_w, sub_h) = Picture::subsampling(sps.chroma_format_idc);
        Filter {
            deblock: deblock::Params {
                cb_qp_offset: pps.cb_qp_offset,
                cr_qp_offset: pps.cr_qp_offset,
                filter_across_tiles: pps.loop_filter_across_tiles,
                sub_w,
                sub_h,
                chroma_420: sps.chroma_format_idc == 1,
                pcm_loop_filter_disabled: sps.pcm_loop_filter_disabled,
                bit_depth: [sps.bit_depth_luma, sps.bit_depth_chroma],
            },
            log2_ctb: sps.log2_ctb,
            sao: sps.sao_enabled,
        }
    }

    /// Filters row `row`, once it and every row above are decoded, and
    /// publishes the samples that no later row can change. For a picture of
    /// separate colour planes `only` names the plane; it is not published.
    fn row(
        &self,
        pic: &mut Picture,
        only: Option<(usize, &PicInfo)>,
        params: &[sao::SaoInfo],
        row: usize,
        writer: &mut Writer,
    ) {
        let ctb = 1usize << self.log2_ctb;
        let height = pic.height;
        let first_row = pic.first_row;
        let first_rows = [0, 1, 2].map(|c| pic.first_row_of(c));
        let Picture { info, slices, y, u, v, .. } = pic;
        let info = only.map_or(&*info, |(_, info)| info);
        let component = only.map(|(c, _)| c);
        let cells = row * ctb / 4..((row + 1) * ctb / 4).min(info.height4);
        if slices.iter().any(|slice| slice.deblock) {
            let input = deblock::Input { info, slices, params: &self.deblock, first_row };
            input.filter([&mut *y, &mut *u, &mut *v], cells, component);
        }
        if component.map_or(true, |c| c == 0) {
            let blocks = info.width4.div_ceil(4);
            let mut motion = Vec::with_capacity(blocks * ctb / 16);
            for y in (row * ctb..((row + 1) * ctb).min(height)).step_by(16) {
                motion.extend((0..blocks).map(|x| col_motion(info, slices, x * 16, y)));
            }
            writer.motion(row, motion);
        }
        // Deblocking the next row changes up to three luma rows of this one,
        // and SAO looks one row further. In 4:2:0 chroma that is one and one.
        let last = (row + 1) * ctb >= height;
        let end = if last { height } else { (row + 1) * ctb - 4 };
        for (c, plane) in [&*y, &*u, &*v].into_iter().enumerate() {
            if plane.width == 0 || component.map_or(false, |only| only != c) {
                continue;
            }
            let (sub_w, sub_h) = if c == 0 { (1, 1) } else { (self.deblock.sub_w, self.deblock.sub_h) };
            let input = sao::Input {
                params,
                component: if component.is_some() { 0 } else { c },
                info,
                slices,
                filter_across_tiles: self.deblock.filter_across_tiles,
                keep_pcm: self.deblock.pcm_loop_filter_disabled,
                log2_ctb: self.log2_ctb,
                sub_w,
                sub_h,
                bit_depth: self.deblock.bit_depth[(c != 0) as usize],
                first_row: first_rows[c],
            };
            let (from, out) = writer.rows(c, end);
            match out {
                StoredMut::Bytes(out) => finish_rows(plane, first_rows[c], out, from, self.sao.then_some(&input)),
                StoredMut::Words(out) => finish_rows(plane, first_rows[c], out, from, self.sao.then_some(&input)),
            }
        }
        if component.is_none() {
            writer.publish(end);
        }
    }
}

/// Writes finished rows of a plane from row `from` on, through SAO if used.
fn finish_rows<T: Sample>(
    plane: &Plane,
    first_row: usize,
    out: &mut [T],
    from: usize,
    sao: Option<&sao::Input>,
) {
    let rows = from..from + out.len() / plane.width;
    match sao {
        Some(input) => input.filter(plane, out, rows),
        None => sao::store(out, &plane.data[(from - first_row) * plane.width..][..out.len()]),
    }
}

/// Filters a picture whose colour planes were coded as separate monochrome
/// pictures, each with its own metadata, once all three are decoded.
fn filter_separate_planes(seed: &mut PictureSeed, sps: &Sps, pps: &Pps, writer: &mut Writer) {
    let filter = Filter::new(sps, pps);
    let ctbs = seed.sao.len() / 3;
    let infos = std::mem::take(&mut seed.pic.infos);
    let rows = seed.row_ctbs.len();
    for (c, info) in infos.iter().enumerate() {
        let Some(info) = info else { continue };
        for row in 0..rows {
            // Nothing is published in between, so the planes are written from
            // the top each time, up to the row that is final.
            filter.row(&mut seed.pic, Some((c, info)), &seed.sao[c * ctbs..], row, writer);
        }
    }
}

/// The motion that later pictures may predict from, at the top left cell of a
/// 16x16 block (8.5.3.2.8).
fn col_motion(info: &PicInfo, slices: &[SliceParams], x: usize, y: usize) -> ColMotion {
    let i = info.index(x, y);
    if matches!(info.pred_mode[i], PRED_INTRA | PRED_PCM) {
        return ColMotion::default();
    }
    let slice = &slices[info.slice_id[i] as usize];
    let mut motion = ColMotion { mv: info.mv[i], poc: [0; 2], flags: info.pred_flag[i] };
    for l in 0..2 {
        if motion.flags & (1 << l) != 0 {
            let index = info.ref_idx[i][l].max(0) as usize;
            motion.poc[l] = slice.ref_poc[l].get(index).copied().unwrap_or(0);
            if slice.lt_ref[l].get(index).copied().unwrap_or(false) {
                motion.flags |= 4 << l;
            }
        }
    }
    motion
}

/// One tile of a picture: its rectangle in coding tree blocks and the RBSP
/// offset where its CABAC substream starts.
struct TileJob {
    tile: usize,
    x_ctb: usize,
    y_ctb: usize,
    w_ctb: usize,
    h_ctb: usize,
    start: usize,
}

/// Result of decoding a chunk of tiles on one worker thread.
struct TileChunkResult {
    pic: Picture,
    sao: Vec<sao::SaoInfo>,
    bits: usize,
    /// `(tile, row, col)` of the coding tree block whose
    /// end_of_slice_segment_flag was one, when the slice ended inside the
    /// chunk.
    ended: Option<(usize, usize, usize)>,
    models: [ContextModel; NUM_CONTEXTS],
}

/// Decodes one tile into `d`.  Returns the tile-local position of the coding
/// tree block where end_of_slice_segment_flag fired, if it did.
fn decode_tile(
    d: &mut Dec<'_>,
    job: &TileJob,
    wctb: usize,
    ctb: usize,
    slice_id: u32,
) -> Result<Option<(usize, usize)>> {
    let tile_id = job.tile as u32;
    for row in 0..job.h_ctb {
        for col in 0..job.w_ctb {
            let addr = (job.y_ctb + row) * wctb + (job.x_ctb + col);
            let x = (job.x_ctb + col) * ctb;
            let y = (job.y_ctb + row) * ctb;
            // Mark the CTB before decoding it so neighbours decoded later can
            // tell whether they belong to this slice segment.
            d.pic.info.set_owner(x, y, ctb, slice_id, tile_id);
            if d.sh.sao_luma || d.sh.sao_chroma {
                d.read_sao(addr)?;
            }
            d.coding_quadtree(x, y, d.sps.log2_ctb)?;
            if d.terminate() != 0 {
                return Ok(Some((row, col)));
            }
        }
    }
    Ok(None)
}

/// Clears the planes of one tile rectangle in a worker picture.
fn clear_tile(pic: &mut Picture, job: &TileJob, ctb: usize) {
    let x0 = (job.x_ctb * ctb).min(pic.width);
    let x1 = ((job.x_ctb + job.w_ctb) * ctb).min(pic.width);
    let y0 = (job.y_ctb * ctb).min(pic.height);
    let y1 = ((job.y_ctb + job.h_ctb) * ctb).min(pic.height);
    pic.y.clear_rect(x0, y0, x1, y1);
    let (sx, sy) = (pic.sub_w, pic.sub_h);
    let cx0 = (x0 / sx).min(pic.u.width);
    let cx1 = (x1 / sx).min(pic.u.width);
    let cy0 = (y0 / sy).min(pic.u.height);
    let cy1 = (y1 / sy).min(pic.u.height);
    pic.u.clear_rect(cx0, cy0, cx1, cy1);
    pic.v.clear_rect(cx0, cy0, cx1, cy1);
}

/// Copies the planes and per-cell metadata of one tile from a worker picture
/// into the output picture.
fn merge_tile(dst: &mut Picture, src: &Picture, job: &TileJob, ctb: usize) {
    let x0 = (job.x_ctb * ctb).min(dst.width);
    let x1 = ((job.x_ctb + job.w_ctb) * ctb).min(dst.width);
    let y0 = (job.y_ctb * ctb).min(dst.height);
    let y1 = ((job.y_ctb + job.h_ctb) * ctb).min(dst.height);
    dst.y.copy_rect_from(&src.y, x0, y0, x1, y1);
    let (sx, sy) = (dst.sub_w, dst.sub_h);
    let cx0 = (x0 / sx).min(dst.u.width);
    let cx1 = (x1 / sx).min(dst.u.width);
    let cy0 = (y0 / sy).min(dst.u.height);
    let cy1 = (y1 / sy).min(dst.u.height);
    dst.u.copy_rect_from(&src.u, cx0, cy0, cx1, cy1);
    dst.v.copy_rect_from(&src.v, cx0, cy0, cx1, cy1);
    let (w4, h4) = (dst.info.width4, dst.info.height4);
    dst.info.copy_rect_from(
        &src.info,
        (x0 / 4).min(w4),
        (y0 / 4).min(h4),
        (x1 / 4).min(w4),
        (y1 / 4).min(h4),
    );
}

struct Dec<'a> {
    sps: &'a Sps,
    pps: &'a Pps,
    sh: &'a SliceHeader,
    lists: &'a RefLists,
    /// Merge flag of the prediction unit being parsed.
    merge_flag: bool,
    cabac: CabacDecoder<'a>,
    models: [ContextModel; NUM_CONTEXTS],
    pic: Picture,
    slice_qp: i32,
    first_qp_group: bool,
    /// QP of the last completed quantization group, used as the prediction
    /// when a group has no available neighbour (H.265 8.6.1).
    last_qpy: i32,
    /// Top left corner of the current quantization group, or usize::MAX
    /// before the first one was entered.
    qg_x: usize,
    qg_y: usize,
    /// QP predicted for the current quantization group (H.265 8.6.1); the
    /// group's cu_qp_delta is applied only to the unit that codes it.
    qg_qp: i32,
    qp_y: i32,
    cu_qp_delta_coded: bool,
    /// Colour plane of this slice segment when the SPS splits the picture
    /// into one monochrome slice per plane (`separate_colour_plane_flag`):
    /// the coded component is `plane_id`, stored 0 for ordinary slices.
    plane_id: usize,
    /// Number of coding tree blocks in the picture, for per-plane SAO
    /// parameter slots in separate-plane pictures.
    ctb_count: usize,
    chroma_off_cb: i32,
    chroma_off_cr: i32,
    /// Whether this coding unit's chroma QP offset was coded already
    /// (H.265 7.3.8.15); reset in the coding quadtree at qualifying
    /// sizes (7.3.8.3).
    cu_chroma_qp_offset_coded: bool,
    /// ResScaleVal per chroma component for the current transform
    /// unit (H.265 7.4.9.12), Cb then Cr.
    res_scale_val: [i32; 2],
    /// Luma residual samples of the current transform unit, kept for
    /// the cross-component residual modification (H.265 8.6.6).
    luma_res: [i32; 1024],
    pred_mode: u8,
    part: u8,
    intra_split: bool,
    intra_luma: [u8; 4],
    intra_chroma: u8,
    max_trafo_depth: u32,
    cu_transquant_bypass: bool,
    /// Sample adaptive offset parameters of every coding tree block.
    sao: Vec<sao::SaoInfo>,
    /// Scratch for the coefficients of the transform block being decoded.
    /// Reused across blocks so a transform block costs no allocation.
    res_scratch: [i32; 1024],
    /// Scratch for the reconstructed residual samples of the block.
    res_out: [i32; 1024],
    /// Buffers of the motion compensation, reused from unit to unit.
    pred_scratch: crate::mc::Scratch,
}

/// Adds one row of reconstructed residual samples to a plane row, clamped to
/// the component range `[0, max]`.
#[inline]
fn add_residual_row(dst: &mut [u16], src: &[i32], max: i32) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the feature was checked above.
        unsafe { add_residual_row_avx2(dst, src, max) };
        return;
    }
    for (d, s) in dst.iter_mut().zip(src) {
        *d = (*d as i32 + *s).clamp(0, max) as u16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_residual_row_avx2(dst: &mut [u16], src: &[i32], max: i32) {
    use std::arch::x86_64::*;
    let n = src.len();
    let zero = _mm_setzero_si128();
    let vmax = _mm_set1_epi32(max);
    let mut i = 0usize;
    while i + 8 <= n {
        let d16 = _mm_loadu_si128(dst.as_ptr().add(i) as *const __m128i);
        let lo = _mm_add_epi32(
            _mm_cvtepu16_epi32(d16),
            _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i),
        );
        let hi = _mm_add_epi32(
            _mm_cvtepu16_epi32(_mm_srli_si128(d16, 8)),
            _mm_loadu_si128(src.as_ptr().add(i + 4) as *const __m128i),
        );
        let lo = _mm_min_epi32(_mm_max_epi32(lo, zero), vmax);
        let hi = _mm_min_epi32(_mm_max_epi32(hi, zero), vmax);
        _mm_storeu_si128(
            dst.as_mut_ptr().add(i) as *mut __m128i,
            _mm_packus_epi32(lo, hi),
        );
        i += 8;
    }
    if i + 4 <= n {
        let d16 = _mm_loadl_epi64(dst.as_ptr().add(i) as *const __m128i);
        let v = _mm_add_epi32(
            _mm_cvtepu16_epi32(d16),
            _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i),
        );
        let v = _mm_min_epi32(_mm_max_epi32(v, zero), vmax);
        _mm_storel_epi64(
            dst.as_mut_ptr().add(i) as *mut __m128i,
            _mm_packus_epi32(v, v),
        );
        i += 4;
    }
    while i < n {
        dst[i] = (dst[i] as i32 + src[i]).clamp(0, max) as u16;
        i += 1;
    }
}

#[cfg(feature = "debug-traces")]
fn trace_bins() -> bool {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| crate::trace::enabled("OC_BINS"))
}

/// Release builds have no tracing: the check folds away completely instead of
/// doing a OnceLock load on every bin.
#[cfg(not(feature = "debug-traces"))]
#[inline(always)]
fn trace_bins() -> bool {
    false
}

/// What motion compensation needs to know about the slice, borrowed field by
/// field so that the planes of the picture stay free to be written.
fn motion_ctx<'c>(
    info: &'c PicInfo,
    lists: &'c RefLists,
    sps: &Sps,
    pps: &Pps,
    sh: &SliceHeader,
    poc: i32,
    part: u8,
) -> motion::Ctx<'c> {
    motion::Ctx {
        info,
        lists,
        width: sps.width as usize,
        height: sps.height as usize,
        poc,
        slice_type: sh.slice_type,
        part,
        log2_ctb: sps.log2_ctb,
        log2_min_tb: sps.log2_min_tb,
        ctb_per_row: sps.pic_width_in_ctbs() as usize,
        log2_parallel_merge: pps.log2_parallel_merge_level,
        temporal_mvp: sh.temporal_mvp,
        collocated_from_l0: sh.collocated_from_l0,
        num_ref_l0: sh.num_ref_idx_l0 as usize,
        num_ref_l1: sh.num_ref_idx_l1 as usize,
    }
}

impl<'a> Dec<'a> {
    /// Builds the decoder state for one tile (or a whole slice segment
    /// without tiles).  Every field starts from its picture-initial value so
    /// a worker thread can reuse a `Dec` for several tiles of a picture.
    #[allow(clippy::too_many_arguments)]
    fn new(
        sps: &'a Sps,
        pps: &'a Pps,
        sh: &'a SliceHeader,
        lists: &'a RefLists,
        slice_qp: i32,
        pic: Picture,
        sao: Vec<sao::SaoInfo>,
        models: [ContextModel; NUM_CONTEXTS],
        cabac: CabacDecoder<'a>,
    ) -> Dec<'a> {
        let ctb_count = sps.pic_width_in_ctbs() as usize * sps.pic_height_in_ctbs() as usize;
        Dec {
            sps,
            pps,
            sh,
            lists,
            merge_flag: false,
            cabac,
            models,
            pic,
            slice_qp,
            first_qp_group: true,
            last_qpy: slice_qp,
            qg_x: usize::MAX,
            qg_y: usize::MAX,
            qg_qp: slice_qp,
            qp_y: slice_qp,
            cu_qp_delta_coded: false,
            plane_id: if sps.separate_colour_plane {
                sh.colour_plane_id as usize
            } else {
                0
            },
            ctb_count,
            chroma_off_cb: 0,
            chroma_off_cr: 0,
            cu_chroma_qp_offset_coded: false,
            res_scale_val: [0, 0],
            luma_res: [0; 1024],
            pred_mode: PRED_INTRA,
            part: PART_2NX2N,
            intra_split: false,
            intra_luma: [1; 4],
            intra_chroma: 1,
            max_trafo_depth: 0,
            cu_transquant_bypass: false,
            sao,
            res_scratch: [0; 1024],
            res_out: [0; 1024],
            pred_scratch: Default::default(),
        }
    }

    /// Restarts the entropy coder at the entry point of another tile of the
    /// same picture (H.265 9.3.1).
    fn begin_tile(&mut self, rbsp: &'a [u8], start: usize, init_type: usize, slice_qp: i32) -> Result<()> {
        self.cabac = CabacDecoder::new(&rbsp[start.min(rbsp.len() - 1)..])?;
        self.start_substream(init_contexts(init_type, slice_qp));
        Ok(())
    }

    /// Resets what does not carry over into a new tile or wavefront row: the
    /// context models, which start as `models`, the rice statistics and the
    /// QP prediction (9.3.1, 8.6.1).
    fn start_substream(&mut self, models: [ContextModel; NUM_CONTEXTS]) {
        self.models = models;
        self.first_qp_group = true;
        self.qg_x = usize::MAX;
        self.qg_y = usize::MAX;
        self.qg_qp = self.slice_qp;
        self.qp_y = self.slice_qp;
    }

    fn bin(&mut self, ctx: usize) -> u32 {
        let before = self.cabac.bit_position();
        let v = self.cabac.decode_bin(&mut self.models[ctx]);
        if trace_bins() {
            eprintln!("BIN {} {} {}", before, ctx, v);
        }
        v
    }

    fn bypass(&mut self) -> u32 {
        let before = self.cabac.bit_position();
        let v = self.cabac.decode_bypass();
        if trace_bins() {
            eprintln!("BYP {} {}", before, v);
        }
        v
    }

    fn terminate(&mut self) -> u32 {
        self.cabac.decode_terminate()
    }

    fn bit_depth(&self, cidx: usize) -> u32 {
        if cidx == 0 {
            self.sps.bit_depth_luma
        } else {
            self.sps.bit_depth_chroma
        }
    }

    fn width(&self) -> usize {
        self.sps.width as usize
    }

    /// True when this slice segment codes one colour plane of a
    /// separate-plane picture as a monochrome slice.
    /// True when this slice segment codes a single component: a
    /// monochrome (4:0:0) picture, or one colour plane of a
    /// separate-plane picture.
    fn mono_slice(&self) -> bool {
        self.sps.separate_colour_plane || self.sps.chroma_format_idc == 0
    }

    /// SAO parameter slot base for this slice's plane.
    fn sao_base(&self) -> usize {
        if self.mono_slice() {
            self.plane_id * self.ctb_count
        } else {
            0
        }
    }

    fn height(&self) -> usize {
        self.sps.height as usize
    }

    /// Whether a neighbouring sample belongs to the same slice segment.
    ///
    /// Samples from a different slice are not available for intra prediction,
    /// CABAC context selection or motion candidate derivation (H.265 8.4.2).
    fn same_slice(&self, x: usize, y: usize, nx: usize, ny: usize) -> bool {
        if nx >= self.width() || ny >= self.height() {
            return false;
        }
        let info = &self.pic.info;
        let a = info.index(x, y);
        let b = info.index(nx, ny);
        // Slice and tile are recorded per 4x4 cell when the coding tree
        // block is tagged before decoding it.  Comparing them directly
        // avoids recomputing the tile layout (two divisions and a table
        // walk) on every block of every picture.
        info.slice_id[a] == info.slice_id[b] && info.tile_id[a] == info.tile_id[b]
    }

    /// Reads the sample adaptive offset parameters of one coding tree block
    /// (H.265 7.3.8.3).
    fn read_sao(&mut self, addr: usize) -> Result<()> {
        let wctb = self.sps.pic_width_in_ctbs() as usize;
        // A merge flag is coded when the neighbouring block is in the picture,
        // the slice, which may span several segments, and the tile (7.3.8.3).
        let ctb = self.sps.ctb_size() as usize;
        let (x, y) = (addr % wctb * ctb, addr / wctb * ctb);
        let left_ok = x > 0 && self.same_slice(x, y, x - ctb, y);
        let up_ok = y > 0 && self.same_slice(x, y, x, y - ctb);
        let mut merge_left = false;
        let mut merge_up = false;
        if left_ok {
            merge_left = self.bin(SAO_MERGE) != 0;
        }
        if up_ok && !merge_left {
            merge_up = self.bin(SAO_MERGE) != 0;
        }
        let pbase = self.sao_base();
        if merge_left {
            self.sao[pbase + addr] = self.sao[pbase + addr - 1];
            return Ok(());
        }
        if merge_up {
            self.sao[pbase + addr] = self.sao[pbase + addr - wctb];
            return Ok(());
        }
        let mut info = sao::SaoInfo::default();
        for c in 0..3 {
            let enabled = (c == 0 && self.sh.sao_luma) || (c > 0 && self.sh.sao_chroma);
            if !enabled {
                continue;
            }
            let ty = match c {
                0 => {
                    let t = self.sao_type_idx()?;
                    info.set_offset_type(0, t);
                    t
                }
                1 => {
                    let t = self.sao_type_idx()?;
                    info.set_offset_type(1, t);
                    info.set_offset_type(2, t);
                    t
                }
                _ => info.offset_type(1),
            };
            if ty == 0 {
                continue;
            }
            let bit_depth = if c == 0 { self.sps.bit_depth_luma } else { self.sps.bit_depth_chroma };
            let c_max = (1u32 << (bit_depth.min(10) - 5)) - 1;
            let mut magnitude = [0u32; 4];
            for m in magnitude.iter_mut() {
                *m = self.cabac.decode_unary_bypass(c_max);
            }
            if crate::trace::enabled("OC_BINS") {
                eprintln!("sao c{} type {} abs {:?}", c, ty, magnitude);
            }
            #[allow(unused_assignments)]
            let mut scales = 1i32;
            let mut signs = [1i32; 4];
            if ty == 1 {
                for (i, m) in magnitude.iter().enumerate() {
                    if *m != 0 {
                        signs[i] = if self.bypass() != 0 { -1 } else { 1 };
                    }
                }
                info.band_position[c] = self.cabac.read_bypass_bits(5) as u8;
            } else {
                // The edge class is only coded for luma and the first chroma
                // component; the second chroma component reuses it.
                signs = [1, 1, -1, -1];
                if c < 2 {
                    let class = self.cabac.read_bypass_bits(2) as u8;
                    info.set_edge_class(c, class);
                    if c == 1 {
                        info.set_edge_class(2, class);
                    }
                }
            }
            let scale = if c == 0 {
                self.pps.log2_sao_offset_scale_luma
            } else {
                self.pps.log2_sao_offset_scale_chroma
            };
            scales = 1 << scale;
            for i in 0..4 {
                info.offsets[c][i] = signs[i] * (magnitude[i] as i32) * scales;
            }
        }
        self.sao[pbase + addr] = info;
        Ok(())
    }

    /// sao_type_idx: one context coded bin, and a bypass bin for the class.
    fn sao_type_idx(&mut self) -> Result<u8> {
        if self.bin(SAO_TYPE) == 0 {
            return Ok(0);
        }
        if self.bypass() == 0 {
            Ok(1)
        } else {
            Ok(2)
        }
    }

    fn coding_quadtree(&mut self, x0: usize, y0: usize, log2_cb: u32) -> Result<()> {
        let w = self.width();
        let h = self.height();
        if x0 >= w || y0 >= h {
            return Ok(());
        }
        let cb = 1usize << log2_cb;
        let min_log2 = self.sps.log2_min_cb;
        // H.265 7.3.8.3: at quadtree nodes at least the minimum chroma
        // QP offset size, the per-CU coded flag resets.
        if self.sh.cu_chroma_qp_offset_enabled
            && log2_cb >= self.sps.log2_ctb.saturating_sub(self.pps.diff_cu_chroma_qp_offset_depth)
        {
            self.cu_chroma_qp_offset_coded = false;
        }
        let fully = x0 + cb <= w && y0 + cb <= h;
        let split = if log2_cb > min_log2 {
            if fully {
                let ctb_depth = self.sps.log2_ctb - log2_cb;
                let mut inc = 0usize;
                if x0 > 0 && self.same_slice(x0, y0, x0 - 1, y0) {
                    let left = self.sps.log2_ctb - self.pic.info.log2_cb[self.pic.info.index(x0 - 1, y0)] as u32;
                    if left > ctb_depth {
                        inc += 1;
                    }
                }
                if y0 > 0 && self.same_slice(x0, y0, x0, y0 - 1) {
                    let top = self.sps.log2_ctb - self.pic.info.log2_cb[self.pic.info.index(x0, y0 - 1)] as u32;
                    if top > ctb_depth {
                        inc += 1;
                    }
                }
                self.bin(SPLIT_CU + inc) != 0
            } else {
                true
            }
        } else {
            false
        };
        if split {
            let half = cb >> 1;
            self.coding_quadtree(x0, y0, log2_cb - 1)?;
            self.coding_quadtree(x0 + half, y0, log2_cb - 1)?;
            self.coding_quadtree(x0, y0 + half, log2_cb - 1)?;
            self.coding_quadtree(x0 + half, y0 + half, log2_cb - 1)?;
        } else {
            self.coding_unit(x0, y0, log2_cb)?;
        }
        Ok(())
    }

    fn coding_unit(&mut self, x0: usize, y0: usize, log2_cb: u32) -> Result<()> {
        let cb = 1usize << log2_cb;
        let min_log2 = self.sps.log2_min_cb;
        // intra_split belongs to the coding unit that is being parsed: it is
        // only meaningful for an intra unit partitioned NxN, where it forces
        // the transform tree to split at depth zero (H.265 7.3.8.8).  Leaving
        // it set would make the next inter unit skip its split_transform_flag
        // and lose CABAC synchronisation.
        self.intra_split = false;
        // H.265 7.3.8.10: cu_qp_delta_abs is coded once per quantization group,
        // at the first transform unit of the group that carries coefficients.
        let qg_shift = self.sps.log2_ctb - self.pps.diff_cu_qp_delta_depth;
        let qg_mask = if qg_shift >= 32 { 0 } else { (1usize << qg_shift) - 1 };
        let (xq, yq) = (x0 & !qg_mask, y0 & !qg_mask);
        if (xq, yq) != (self.qg_x, self.qg_y) {
            self.last_qpy = self.qp_y;
            self.qg_x = xq;
            self.qg_y = yq;
            self.cu_qp_delta_coded = false;
            self.qg_qp = self.derive_qp_pred(xq, yq);
            self.first_qp_group = false;
        }
        self.qp_y = self.qg_qp;

        // H.265 7.3.8.5: cu_transquant_bypass_flag precedes cu_skip_flag.
        self.cu_transquant_bypass = self.pps.transquant_bypass_enabled && self.bin(TRANSQUANT) != 0;
        if self.cu_transquant_bypass {
            self.pic.info.set_bypass(x0, y0, cb, cb);
        }

        let mut skip = false;
        if self.sh.slice_type != SliceType::I {
            let mut inc = 0usize;
            if x0 > 0
                && self.same_slice(x0, y0, x0 - 1, y0)
                && self.pic.info.skip[self.pic.info.index(x0 - 1, y0)] != 0
            {
                inc += 1;
            }
            if y0 > 0
                && self.same_slice(x0, y0, x0, y0 - 1)
                && self.pic.info.skip[self.pic.info.index(x0, y0 - 1)] != 0
            {
                inc += 1;
            }
            skip = self.bin(CU_SKIP + inc) != 0;
        }
        self.pic.info.set_skip(x0, y0, cb, cb, skip);
        self.pred_mode = if skip {
            PRED_SKIP
        } else if self.sh.slice_type == SliceType::I {
            PRED_INTRA
        } else if self.bin(PRED_MODE) != 0 {
            PRED_INTRA
        } else {
            PRED_INTER
        };

        if skip {
            // Skip mode is a single 2Nx2N merge mode unit without residual.
            self.pic.info.set_pred(x0, y0, cb, cb, PRED_SKIP, log2_cb as u8);
            self.part = PART_2NX2N;
            self.merge_flag = true;
            self.inter_prediction_unit(x0, y0, cb, 0, 0, x0, y0, cb, cb)?;
            self.pic.info.set_qp(x0, y0, cb, cb, self.qp_y as i16);
            // A skip unit carries no transform tree; the whole coding unit
            // acts as one transform block for deblocking boundary detection.
            self.assign_cu_tu(x0, y0, cb);
            return Ok(());
        }
        let pred_intra = self.pred_mode == PRED_INTRA;
        let part = if pred_intra {
            if log2_cb == min_log2 {
                // H.265 7.3.8.5 binarisation: 1 is 2Nx2N, 0 is NxN.
                if self.bin(PART_MODE) != 0 {
                    PART_2NX2N
                } else {
                    PART_NXN
                }
            } else {
                PART_2NX2N
            }
        } else {
            self.decode_part_mode(log2_cb)?
        };
        self.part = part;
        if !pred_intra {
            if self.mono_slice() {
                return Err(Error::Unsupported("monochrome/separate-plane inter prediction"));
            }
            self.pic.info.set_pred(x0, y0, cb, cb, self.pred_mode, log2_cb as u8);
            let ct_depth = self.sps.log2_ctb - log2_cb;
            self.inter_prediction_units(x0, y0, cb, ct_depth, part)?;
            // H.265 7.3.8.10: rqt_root_cbf is inferred for merge mode 2Nx2N.
            let root_cbf = if part == PART_2NX2N && self.merge_flag {
                true
            } else {
                self.bin(RQT_ROOT_CBF) != 0
            };
            if root_cbf {
                self.max_trafo_depth = self.sps.max_transform_hierarchy_depth_inter;
                self.transform_tree(x0, y0, x0, y0, log2_cb, 0, 0, 1, 1)?;
            } else {
                self.assign_cu_tu(x0, y0, cb);
            }
            self.mark_partition(x0, y0, cb, part);
            self.pic.info.set_qp(x0, y0, cb, cb, self.qp_y as i16);
            return Ok(());
        }

        // PCM samples (H.265 7.3.8.4 / 8.4.4.4): the terminate bin was the
        // pcm_flag; raw samples follow at a byte boundary and the arithmetic
        // coder restarts afterwards.
        let pcm_allowed = part == PART_2NX2N
            && self.sps.pcm_enabled
            && log2_cb >= self.sps.log2_min_pcm_cb
            && log2_cb <= self.sps.log2_min_pcm_cb.saturating_add(self.sps.log2_diff_max_min_pcm_cb);
        if pcm_allowed && self.terminate() != 0 {
            self.decode_pcm_block(x0, y0, log2_cb)?;
            self.assign_cu_tu(x0, y0, cb);
            self.pic.info.set_pred(x0, y0, cb, cb, PRED_PCM, log2_cb as u8);
            self.pic.info.set_qp(x0, y0, cb, cb, self.qp_y as i16);
            return Ok(());
        }
        if trace_bins() {
            eprintln!("-- cu ({},{}) log2 {}", x0, y0, log2_cb);
        }
        self.pic.info.set_pred(x0, y0, cb, cb, self.pred_mode, log2_cb as u8);
        self.intra_prediction_unit(x0, y0, log2_cb, part)?;
        // The chroma coded block flags are bit masks: 4:2:2 codes two of them.
        // Monochrome slices never code chroma blocks, so their flags start
        // at zero (otherwise transform_unit would treat an empty TU as
        // coded and consume a cu_qp_delta that is not in the stream).
        let (cbf_cb, cbf_cr) = if self.mono_slice() { (0u8, 0u8) } else { (1u8, 1u8) };
        self.transform_tree(x0, y0, x0, y0, log2_cb, 0, 0, cbf_cb, cbf_cr)?;

        self.pic.info.set_qp(x0, y0, cb, cb, self.qp_y as i16);
        Ok(())
    }

    /// Reads the raw samples of a PCM coding unit after its terminate-bin
    /// pcm_flag (H.265 8.4.4.4): byte alignment, one raw sample per coded
    /// position at the PCM bit depth scaled to the picture bit depth, then
    /// the arithmetic coder restarts at the next byte.
    fn decode_pcm_block(&mut self, x0: usize, y0: usize, log2_cb: u32) -> Result<()> {
        let n = 1usize << log2_cb;
        let start = self.cabac.pcm_position();
        let mut samples = crate::bitreader::BitReader::new(self.cabac.data());
        samples.set_bit_pos(start * 8);
        let mono = self.pic.chroma_format_idc == 0;
        for c in 0..3 {
            if c > 0 && mono {
                break;
            }
            let (sx, sy) = (self.pic.shift_x(c), self.pic.shift_y(c));
            let (cx, cy) = (x0 >> sx, y0 >> sy);
            let (cw, ch) = (n >> sx, n >> sy);
            let pcm_bd = if c == 0 {
                self.sps.pcm_bit_depth_luma
            } else {
                self.sps.pcm_bit_depth_chroma
            };
            let bd = self.bit_depth(c);
            let cy = cy - self.pic.first_row_of(c);
            let plane = self.pic.plane_mut(c);
            for yy in 0..ch {
                for xx in 0..cw {
                    let v = samples.u(pcm_bd)? as i32;
                    let scaled = if bd >= pcm_bd {
                        v << (bd - pcm_bd)
                    } else {
                        v >> (pcm_bd - bd)
                    };
                    plane.set(cx + xx, cy + yy, scaled.max(0) as u16);
                }
            }
        }
        self.cabac.restart(samples.bit_pos().div_ceil(8))?;
        self.pic.info.set_pcm(x0, y0, n, n);
        Ok(())
    }

    /// Marks a coding unit without a transform tree as a single transform
    /// block, so the deblocking filter sees its edges (H.265 8.7.2.1).
    fn assign_cu_tu(&mut self, x0: usize, y0: usize, cb: usize) {
        self.pic.info.set_tu(x0, y0, cb, false);
    }

    /// Marks the edges between the prediction blocks of a coding unit, which
    /// the deblocking filter needs to know (8.7.2.3).
    fn mark_partition(&mut self, x0: usize, y0: usize, cb: usize, part: u8) {
        let info = &mut self.pic.info;
        match part {
            PART_NX2N | PART_NXN => info.set_pu_edge(x0 + cb / 2, y0, 0, cb),
            PART_NLX2N => info.set_pu_edge(x0 + cb / 4, y0, 0, cb),
            PART_NRX2N => info.set_pu_edge(x0 + 3 * cb / 4, y0, 0, cb),
            _ => {}
        }
        match part {
            PART_2NXN | PART_NXN => info.set_pu_edge(x0, y0 + cb / 2, cb, 0),
            PART_2NXNU => info.set_pu_edge(x0, y0 + cb / 4, cb, 0),
            PART_2NXND => info.set_pu_edge(x0, y0 + 3 * cb / 4, cb, 0),
            _ => {}
        }
    }

    /// Whether this picture has decoded the coding tree block at `(x, y)`.
    fn owns(&self, x: usize, y: usize) -> bool {
        self.pic.info.slice_id[self.pic.info.index(x, y)] != u32::MAX
    }

    fn decode_part_mode(&mut self, log2_cb: u32) -> Result<u8> {
        if self.bin(PART_MODE) != 0 {
            return Ok(PART_2NX2N);
        }
        if log2_cb == self.sps.log2_min_cb {
            if self.pred_mode == PRED_INTRA {
                return Ok(PART_NXN);
            }
            if self.bin(PART_MODE + 1) != 0 {
                return Ok(PART_2NXN);
            }
            if log2_cb == 3 {
                return Ok(PART_NX2N);
            }
            if self.bin(PART_MODE + 2) != 0 {
                return Ok(PART_NX2N);
            }
            if log2_cb == 3 {
                return Ok(PART_NXN);
            }
            return Ok(PART_NXN);
        }
        if !self.sps.amp_enabled {
            if self.bin(PART_MODE + 1) != 0 {
                return Ok(PART_2NXN);
            }
            return Ok(PART_NX2N);
        }
        if self.bin(PART_MODE + 1) != 0 {
            if self.bin(PART_MODE + 3) != 0 {
                return Ok(PART_2NXN);
            }
            if self.bypass() != 0 {
                return Ok(PART_2NXND);
            }
            return Ok(PART_2NXNU);
        }
        if self.bin(PART_MODE + 3) != 0 {
            return Ok(PART_NX2N);
        }
        if self.bypass() != 0 {
            return Ok(PART_NRX2N);
        }
        Ok(PART_NLX2N)
    }

    fn intra_prediction_unit(&mut self, x0: usize, y0: usize, log2_cb: u32, part: u8) -> Result<()> {
        let split = part == PART_NXN;
        let side = if split { 2 } else { 1 };
        let pb = (1usize << log2_cb) >> if split { 1 } else { 0 };
        let mut flag = [[false; 2]; 2];
        for i in 0..side {
            for j in 0..side {
                flag[i][j] = self.bin(PREV_INTRA_LUMA_PRED) != 0;
            }
        }
        let mut modes = [0u8; 4];
        for i in 0..side {
            for j in 0..side {
                let px = x0 + pb * j;
                let py = y0 + pb * i;
                let cand = self.mpm_candidates(px, py);
                let mode = if flag[i][j] {
                    let mut idx = 0usize;
                    while idx < 2 && self.bypass() != 0 {
                        idx += 1;
                    }
                    cand[idx]
                } else {
                    let mut rem = 0u32;
                    for _ in 0..5 {
                        rem = (rem << 1) | self.bypass();
                    }
                    let mut sorted = cand;
                    sorted.sort();
                    let mut m = rem as u8;
                    for c in sorted {
                        if m >= c {
                            m += 1;
                        }
                    }
                    m
                };
                modes[2 * i + j] = mode;
                self.intra_luma[2 * i + j] = mode;
                self.pic.info.set_intra(px, py, pb, pb, mode, 0);
            }
        }
        // 4:4:4 codes one chroma prediction mode per prediction block; every
        // 4:2:x format codes a single mode for the whole coding unit.
        // Monochrome slices of a separate-plane picture code no chroma mode.
        if !self.mono_slice() {
            if self.pic.chroma_format_idc == 3 {
                for i in 0..side {
                    for j in 0..side {
                        let (derived, dm) = self.chroma_mode_from(modes[2 * i + j]);
                        let (px, py) = (x0 + pb * j, y0 + pb * i);
                        self.pic.info.set_chroma_mode(px, py, pb, pb, derived);
                        self.pic.info.set_chroma_dm(px, py, pb, pb, dm);
                    }
                }
                self.intra_chroma = self.pic.info.intra_chroma[self.pic.info.index(x0, y0)];
            } else {
                let (derived, dm) = self.chroma_mode_from(modes[0]);
                self.intra_chroma = derived;
                self.pic.info.set_chroma_mode(x0, y0, 1usize << log2_cb, 1usize << log2_cb, derived);
                self.pic.info.set_chroma_dm(x0, y0, 1usize << log2_cb, 1usize << log2_cb, dm);
            }
        }
        self.intra_split = split;
        self.max_trafo_depth = self.sps.max_transform_hierarchy_depth_intra + split as u32;
        Ok(())
    }

    /// Decodes `intra_chroma_pred_mode` and maps it to a prediction mode.
    fn chroma_mode_from(&mut self, luma: u8) -> (u8, bool) {
        let cm = self.bin(INTRA_CHROMA_PRED);
        let chroma = if cm == 0 {
            4u8
        } else {
            ((self.bypass() << 1) | self.bypass()) as u8
        };
        let mut derived = if chroma == 4 {
            luma
        } else if luma == INTRA_CHROMA_TABLE[chroma as usize] {
            34
        } else {
            INTRA_CHROMA_TABLE[chroma as usize]
        };
        // 4:2:2 remaps the direction to account for the unequal subsampling.
        if self.pic.chroma_format_idc == 2 {
            derived = MAP_CHROMA_422[derived as usize];
        }
        (derived, chroma == 4)
    }

    /// The mode a neighbour offers as a candidate: DC unless it is an intra
    /// unit with a mode of its own (8.4.2).
    fn intra_mode_at(&self, x: usize, y: usize) -> u8 {
        if self.pic.info.pred_at(x, y) == PRED_INTRA {
            self.pic.info.intra_luma_at(x, y)
        } else {
            intra::DC
        }
    }

    fn mpm_candidates(&self, x0: usize, y0: usize) -> [u8; 3] {
        let ctb = self.sps.ctb_size() as usize;
        let dc = intra::DC;
        let y0b = y0 % ctb;
        let x0b = x0 % ctb;
        let ctb_left = x0 >= ctb;
        let ctb_up = y0 >= ctb;
        let mut cand_up = if y0 > 0
            && self.same_slice(x0, y0, x0, y0 - 1)
            && (ctb_up || y0b != 0)
        {
            self.intra_mode_at(x0, y0 - 1)
        } else {
            dc
        };
        let cand_left = if x0 > 0
            && self.same_slice(x0, y0, x0 - 1, y0)
            && (ctb_left || x0b != 0)
        {
            self.intra_mode_at(x0 - 1, y0)
        } else {
            dc
        };
        if y0b == 0 {
            cand_up = dc;
        }
        if cand_left == cand_up {
            if cand_left < 2 {
                [intra::PLANAR, intra::DC, 26]
            } else {
                [cand_left, 2 + ((cand_left as i32 - 3 + 32) & 31) as u8, 2 + ((cand_left as i32 - 1) & 31) as u8]
            }
        } else {
            let c2 = if cand_left != intra::PLANAR && cand_up != intra::PLANAR {
                intra::PLANAR
            } else if cand_left != intra::DC && cand_up != intra::DC {
                intra::DC
            } else {
                26
            };
            [cand_left, cand_up, c2]
        }
    }

    /// Merges every prediction unit of an inter coded unit.
    fn inter_prediction_units(
        &mut self,
        x0: usize,
        y0: usize,
        cb: usize,
        ct_depth: u32,
        part: u8,
    ) -> Result<()> {
        let half = cb / 2;
        let quarter = cb / 4;
        let three = cb * 3 / 4;
        let pbs: [(usize, usize, usize, usize); 4] = match part {
            PART_2NX2N => [(0, 0, cb, cb), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)],
            PART_2NXN => [(0, 0, cb, half), (0, half, cb, half), (0, 0, 0, 0), (0, 0, 0, 0)],
            PART_NX2N => [(0, 0, half, cb), (half, 0, half, cb), (0, 0, 0, 0), (0, 0, 0, 0)],
            PART_2NXNU => [(0, 0, cb, quarter), (0, quarter, cb, three), (0, 0, 0, 0), (0, 0, 0, 0)],
            PART_2NXND => [(0, 0, cb, three), (0, three, cb, quarter), (0, 0, 0, 0), (0, 0, 0, 0)],
            PART_NLX2N => [(0, 0, quarter, cb), (quarter, 0, three, cb), (0, 0, 0, 0), (0, 0, 0, 0)],
            PART_NRX2N => [(0, 0, three, cb), (three, 0, quarter, cb), (0, 0, 0, 0), (0, 0, 0, 0)],
            _ => [
                (0, 0, half, half),
                (half, 0, half, half),
                (0, half, half, half),
                (half, half, half, half),
            ],
        };
        let count = match part {
            PART_2NX2N => 1,
            PART_NXN => 4,
            _ => 2,
        };
        for (i, &(xb, yb, w, h)) in pbs.iter().take(count).enumerate() {
            self.inter_prediction_unit(x0, y0, cb, ct_depth, i, x0 + xb, y0 + yb, w, h)?;
        }
        Ok(())
    }
    /// A context view of the decoder used by the motion compensation code.
    fn inter_ctx(&self) -> motion::Ctx<'_> {
        motion_ctx(&self.pic.info, self.lists, self.sps, self.pps, self.sh, self.pic.poc, self.part)
    }

    /// Decodes the syntax of one prediction unit and reconstructs it.
    #[allow(clippy::too_many_arguments)]
    fn inter_prediction_unit(
        &mut self,
        xc: usize,
        yc: usize,
        ncs: usize,
        ct_depth: u32,
        part_idx: usize,
        xp: usize,
        yp: usize,
        npbw: usize,
        npbh: usize,
    ) -> Result<()> {
        let merge = if self.pred_mode == PRED_SKIP {
            true
        } else {
            self.bin(MERGE_FLAG) != 0
        };
        self.merge_flag = merge;
        let vi = if merge {
            let idx = self.read_merge_idx();
            motion::merge_candidate(
                &self.inter_ctx(),
                xc,
                yc,
                ncs,
                xp,
                yp,
                npbw,
                npbh,
                part_idx,
                self.sh.max_num_merge_cand as usize,
                idx,
            )?
        } else {
            let ipred = self.inter_pred_idc(npbw, npbh, ct_depth);
            let mut ref_idx = [0i8; 2];
            let mut mvd = [[0i32; 2]; 2];
            let mut mvp_flag = [0u32; 2];
            if ipred != PRED_L1 {
                ref_idx[0] = self.read_ref_idx(self.sh.num_ref_idx_l0 as usize);
                mvd[0] = self.read_mvd_coding();
                mvp_flag[0] = self.bin(MVP_LX);
            }
            if ipred != PRED_L0 {
                ref_idx[1] = self.read_ref_idx(self.sh.num_ref_idx_l1 as usize);
                if self.sh.mvd_l1_zero && ipred == PRED_BI {
                    mvd[1] = [0, 0];
                } else {
                    mvd[1] = self.read_mvd_coding();
                }
                mvp_flag[1] = self.bin(MVP_LX);
            }
            let mut vi = Motion::default();
            for l in 0..2 {
                vi.used[l] = match ipred {
                    PRED_L0 => l == 0,
                    PRED_L1 => l == 1,
                    _ => true,
                };
                vi.ref_idx[l] = ref_idx[l];
            }
            let pred_mv = {
                let ctx = self.inter_ctx();
                let mut out = [[0i16; 2]; 2];
                for l in 0..2 {
                    if !vi.used[l] {
                        continue;
                    }
                    let cands = motion::amvp_list(
                        &ctx, xc, yc, ncs, xp, yp, npbw, npbh, part_idx, l,
                        vi.ref_idx[l].max(0) as usize,
                    )?;
                    out[l] = cands[(mvp_flag[l] & 1) as usize];
                }
                out
            };
            for l in 0..2 {
                if !vi.used[l] {
                    continue;
                }
                let x = (pred_mv[l][0] as i32 + mvd[l][0] + 0x10000) & 0xFFFF;
                let y = (pred_mv[l][1] as i32 + mvd[l][1] + 0x10000) & 0xFFFF;
                vi.mv[l] = [
                    (if x >= 0x8000 { x - 0x10000 } else { x }) as i16,
                    (if y >= 0x8000 { y - 0x10000 } else { y }) as i16,
                ];
            }
            vi
        };
        if trace_bins() {
            eprintln!(
                "-- pu ({},{}) {}x{} merge {} ref ({},{}) mv ({},{})/({},{}) used ({},{})",
                xp, yp, npbw, npbh, merge, vi.ref_idx[0], vi.ref_idx[1],
                vi.mv[0][0], vi.mv[0][1], vi.mv[1][0], vi.mv[1][1], vi.used[0], vi.used[1]
            );
        }
        let weighted = match self.sh.slice_type {
            SliceType::P => self.pps.weighted_pred,
            _ => self.pps.weighted_bipred,
        };
        let ctx = motion_ctx(&self.pic.info, self.lists, self.sps, self.pps, self.sh, self.pic.poc, self.part);
        motion::predict(
            &ctx,
            self.sh.pred_weight.as_ref().filter(|_| weighted),
            self.sps,
            [&mut self.pic.y, &mut self.pic.u, &mut self.pic.v],
            self.pic.first_row,
            (xp, yp),
            (npbw, npbh),
            &vi,
            &mut self.pred_scratch,
        )?;
        self.pic.info.set_motion(xp, yp, npbw, npbh, vi);
        Ok(())
    }
    /// inter_pred_idc of a B slice prediction unit (7.3.8.6).
    fn inter_pred_idc(&mut self, npbw: usize, npbh: usize, ct_depth: u32) -> u8 {
        if self.sh.slice_type != SliceType::B {
            return PRED_L0;
        }
        if npbw + npbh == 12 {
            return if self.bin(INTER_PRED + 4) != 0 {
                PRED_L1
            } else {
                PRED_L0
            };
        }
        if self.bin(INTER_PRED + ct_depth as usize) != 0 {
            PRED_BI
        } else if self.bin(INTER_PRED + 4) != 0 {
            PRED_L1
        } else {
            PRED_L0
        }
    }

    /// merge_idx (7.3.8.6): truncated unary, first bin context coded.
    fn read_merge_idx(&mut self) -> usize {
        let max = self.sh.max_num_merge_cand as usize;
        if max <= 1 {
            return 0;
        }
        if self.bin(MERGE_IDX) == 0 {
            return 0;
        }
        let mut idx = 1usize;
        while idx < max - 1 {
            if self.bypass() != 0 {
                idx += 1;
            } else {
                break;
            }
        }
        idx
    }

    /// ref_idx_l0/l1 (7.3.8.6): truncated unary with two context coded bins.
    fn read_ref_idx(&mut self, num: usize) -> i8 {
        if num <= 1 {
            return 0;
        }
        let max = num - 1;
        let mut idx = 0usize;
        let mut bit = self.bin(REF_IDX);
        while bit != 0 {
            idx += 1;
            if idx == max {
                break;
            }
            bit = if idx == 1 {
                self.bin(REF_IDX + 1)
            } else {
                self.bypass()
            };
        }
        idx as i8
    }

    /// mvd_coding (7.3.8.7).
    fn read_mvd_coding(&mut self) -> [i32; 2] {
        let greater0 = [self.bin(ABS_MVD), self.bin(ABS_MVD)];
        let mut greater1 = [0u32; 2];
        for c in 0..2 {
            if greater0[c] != 0 {
                greater1[c] = self.bin(ABS_MVD + 1);
            }
        }
        let mut out = [0i32; 2];
        for c in 0..2 {
            if greater0[c] == 0 {
                continue;
            }
            let abs = if greater1[c] != 0 {
                (self.cabac.decode_bypass_egk(1).unwrap_or(0) as i32 + 2).min(32768)
            } else {
                1
            };
            let sign = self.bypass();
            out[c] = if sign != 0 { -abs } else { abs };
        }
        out
    }

    fn derive_qp_pred(&self, xq: usize, yq: usize) -> i32 {
        let ctb_mask = (1usize << self.sps.log2_ctb) - 1;
        let avail_a = xq > 0
            && (xq & ctb_mask) != 0
            && self.same_slice(xq, yq, xq - 1, yq);
        let avail_b = yq > 0
            && (yq & ctb_mask) != 0
            && self.same_slice(xq, yq, xq, yq - 1);
        // The first group of a slice, a tile or a wavefront row has no
        // previous one to predict from (qPY_PREV, 8.6.1).
        let pred = if self.first_qp_group {
            self.slice_qp
        } else {
            self.last_qpy
        };
        let a = if avail_a { self.pic.info.qp_at(xq - 1, yq) as i32 } else { pred };
        let b = if avail_b { self.pic.info.qp_at(xq, yq - 1) as i32 } else { pred };
        (a + b + 1) >> 1
    }

    fn scan_index(&self, mode: u8, angular_ok: bool) -> u8 {
        if angular_ok {
            if (6..=14).contains(&mode) {
                return SCAN_VERT;
            }
            if (22..=30).contains(&mode) {
                return SCAN_HORIZ;
            }
        }
        SCAN_DIAG
    }

    fn chroma_qp(&self, comp: usize) -> i32 {
        let (off, cu_off, sl) = if comp == 1 {
            (self.pps.cb_qp_offset, self.chroma_off_cb, self.sh.slice_cb_qp_offset)
        } else {
            (self.pps.cr_qp_offset, self.chroma_off_cr, self.sh.slice_cr_qp_offset)
        };
        let bd = self.sps.bit_depth_chroma as i32;
        let qp_bd = 6 * (bd - 8);
        let qp_i = (self.qp_y + off + cu_off + sl).clamp(-qp_bd, 57);
        if self.sps.chroma_format_idc == 1 {
            if qp_i < 30 {
                qp_i
            } else if qp_i > 43 {
                qp_i - 6
            } else {
                CHROMA_QP_420[(qp_i - 30) as usize]
            }
        } else {
            qp_i.min(51)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn transform_tree(
        &mut self,
        x0: usize,
        y0: usize,
        x_base: usize,
        y_base: usize,
        log2_tb: u32,
        trafo_depth: u32,
        blk_idx: usize,
        mut cbf_cb: u8,
        mut cbf_cr: u8,
    ) -> Result<()> {
        // An NxN unit has a mode per quarter, however deep the tree goes.
        let intra_mode = self.pic.info.intra_luma_at(x0, y0);
        let intra_mode_c = self.intra_chroma;
        let max_tb_log2 = self.sps.log2_min_tb + self.sps.log2_diff_max_min_tb;
        // H.265 7.3.8.8: interSplitFlag forces a split at the root of an
        // inter CU whose partition is not 2Nx2N when the transform hierarchy
        // depth is zero.  The flag is inferred, not coded.
        let inter_split = self.sps.max_transform_hierarchy_depth_inter == 0
            && trafo_depth == 0
            && self.pred_mode == PRED_INTER
            && self.part != PART_2NX2N;
        let forced = log2_tb > max_tb_log2 || (self.intra_split && trafo_depth == 0) || inter_split;
        let split = if !forced
            && log2_tb > self.sps.log2_min_tb
            && trafo_depth < self.max_trafo_depth
        {
            self.bin(SPLIT_TRANSFORM + (5 - log2_tb) as usize) != 0
        } else {
            forced
        };
        let chroma_coding = !self.mono_slice() && (log2_tb > 2 || self.pic.chroma_format_idc == 3);
        if chroma_coding {
            if trafo_depth == 0 || cbf_cb != 0 {
                cbf_cb = self.bin(CBF_CHROMA + trafo_depth as usize) as u8;
                if self.two_chroma_tbs() && (!split || log2_tb == 3) {
                    cbf_cb |= (self.bin(CBF_CHROMA + trafo_depth as usize) as u8) << 1;
                }
            }
            if trafo_depth == 0 || cbf_cr != 0 {
                cbf_cr = self.bin(CBF_CHROMA + trafo_depth as usize) as u8;
                if self.two_chroma_tbs() && (!split || log2_tb == 3) {
                    cbf_cr |= (self.bin(CBF_CHROMA + trafo_depth as usize) as u8) << 1;
                }
            }
        }
        if trace_bins() {
            eprintln!(
                "-- tt ({},{}) log2 {} depth {} mode {} split {} cb {} cr {}",
                x0, y0, log2_tb, trafo_depth, self.intra_luma[blk_idx], split, cbf_cb, cbf_cr
            );
        }
        if split {
            let half = 1usize << (log2_tb - 1);
            self.transform_tree(x0, y0, x0, y0, log2_tb - 1, trafo_depth + 1, 0, cbf_cb, cbf_cr)?;
            self.transform_tree(x0 + half, y0, x0, y0, log2_tb - 1, trafo_depth + 1, 1, cbf_cb, cbf_cr)?;
            self.transform_tree(x0, y0 + half, x0, y0, log2_tb - 1, trafo_depth + 1, 2, cbf_cb, cbf_cr)?;
            self.transform_tree(
                x0 + half,
                y0 + half,
                x0,
                y0,
                log2_tb - 1,
                trafo_depth + 1,
                3,
                cbf_cb,
                cbf_cr,
            )?;
            return Ok(());
        }
        let mut cbf_luma = true;
        if self.pred_mode == PRED_INTRA || trafo_depth != 0 || cbf_cb != 0 || cbf_cr != 0 {
            cbf_luma = self.bin(CBF_LUMA + if trafo_depth == 0 { 1 } else { 0 }) != 0;
        }
        self.transform_unit(
            x0,
            y0,
            x_base,
            y_base,
            log2_tb,
            blk_idx,
            cbf_luma,
            cbf_cb,
            cbf_cr,
            intra_mode,
            intra_mode_c,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn transform_unit(
        &mut self,
        x0: usize,
        y0: usize,
        x_base: usize,
        y_base: usize,
        log2_tb: u32,
        blk_idx: usize,
        cbf_luma: bool,
        cbf_cb: u8,
        cbf_cr: u8,
        intra_mode: u8,
        intra_mode_c: u8,
    ) -> Result<()> {
        let n = 1usize << log2_tb;
        // With separate colour planes only the luma one counts as such.
        self.pic.info.set_tu(x0, y0, n, cbf_luma && self.plane_id == 0);
        self.res_scale_val = [0, 0];
        let intra = self.pred_mode == PRED_INTRA;
        if intra {
            // Monochrome slices of a separate-plane picture predict their
            // own colour plane with the luma intra mode.
            let comp = if self.mono_slice() { self.plane_id } else { 0 };
            intra::predict(
                &mut self.pic,
                comp,
                x0,
                y0,
                n,
                intra_mode,
                self.sps.strong_intra_smoothing,
                self.sps.implicit_rdpcm && self.cu_transquant_bypass,
                self.sps.log2_ctb,
                self.sps.log2_min_tb,
            );
        }
        if cbf_luma || cbf_cb != 0 || cbf_cr != 0 {
            if self.pps.cu_qp_delta_enabled && !self.cu_qp_delta_coded {
                let delta = self.decode_cu_qp_delta()?;
                if crate::trace::enabled("OC_TRACE") {
                    eprintln!(
                        "qp delta {} at ({},{}) qg ({},{}) pred {}",
                        delta, x0, y0, self.qg_x, self.qg_y, self.qg_qp
                    );
                }
                self.cu_qp_delta_coded = true;
                self.first_qp_group = false;
                let bd_off = 6 * (self.sps.bit_depth_luma as i32 - 8);
                let range = 52 + bd_off;
                // H.265 8.6.1: the delta applies to this coding unit only; the
                // other units of the group keep the predicted QP.
                self.qg_qp = (self.qg_qp + delta + 52 + 2 * bd_off).rem_euclid(range) - bd_off;
                self.qp_y = self.qg_qp;
            }
            // chroma_qp_offset() (7.3.8.15): once per qualifying CU,
            // between delta_qp and the residuals, when chroma is coded.
            if (cbf_cb != 0 || cbf_cr != 0)
                && !self.cu_transquant_bypass
                && self.sh.cu_chroma_qp_offset_enabled
                && !self.cu_chroma_qp_offset_coded
            {
                self.cu_chroma_qp_offset_coded = true;
                if self.bin(CU_CHROMA_QP_FLAG) != 0 {
                    let idx = if self.pps.chroma_qp_offset_list.len() > 1 {
                        self.read_trunc_unary_ctx(
                            self.pps.chroma_qp_offset_list.len() as u32 - 1,
                            CU_CHROMA_QP_IDX,
                        )
                    } else {
                        0
                    };
                    if let Some(&(cb, cr)) = self.pps.chroma_qp_offset_list.get(idx as usize) {
                        self.chroma_off_cb = cb;
                        self.chroma_off_cr = cr;
                    }
                } else {
                    self.chroma_off_cb = 0;
                    self.chroma_off_cr = 0;
                }
            }
            // H.265 7.4.9.11: the scan order follows the intra prediction mode
            // only for intra blocks that are small enough; every inter block uses
            // the diagonal scan.
            let angular_ok = intra && log2_tb < 4;
            // 4:4:4 codes a chroma mode per prediction block, so the chroma
            // transform block scans with its own mode rather than the coding
            // unit default.
            let intra_mode_c = if self.pic.chroma_format_idc == 3 {
                self.pic.info.intra_chroma[self.pic.info.index(x0, y0)]
            } else {
                intra_mode_c
            };
            let scan_l = self.scan_index(intra_mode, angular_ok);
            let scan_c = self.scan_index(intra_mode_c, angular_ok);
            if self.mono_slice() {
                if cbf_luma {
                    let qp = if self.plane_id == 0 {
                        self.qp_y
                    } else {
                        self.chroma_qp(self.plane_id)
                    };
                    self.residual_block(x0, y0, log2_tb, self.plane_id, scan_l, qp, intra.then_some(intra_mode))?;
                }
                return Ok(());
            }
            if cbf_luma {
                self.residual_block(x0, y0, log2_tb, 0, scan_l, self.qp_y, intra.then_some(intra_mode))?;
            }
            if log2_tb > 2 || self.pic.chroma_format_idc == 3 {
                let log2_c = log2_tb - self.pic.shift_x(1);
                // cross_comp_pred syntax gate (7.3.8.10): CCP enabled,
                // luma coded, and inter or derived (DM) chroma mode.
                let ccp = self.pps.cross_component_prediction_enabled
                    && cbf_luma
                    && (self.pred_mode == PRED_INTER
                        || self.pic.info.intra_chroma_dm_at(x0, y0));
                self.chroma_unit(x0, y0, log2_c, cbf_cb, cbf_cr, scan_c, intra_mode_c, ccp)?;
            } else if blk_idx == 3 {
                self.chroma_unit(x_base, y_base, 2, cbf_cb, cbf_cr, scan_c, intra_mode_c, false)?;
            }
        } else if intra && !self.mono_slice() {
            if log2_tb > 2 || self.pic.chroma_format_idc == 3 {
                let log2_c = log2_tb - self.pic.shift_x(1);
                self.chroma_predict(x0, y0, log2_c, intra_mode_c);
            } else if blk_idx == 3 {
                self.chroma_predict(x_base, y_base, 2, intra_mode_c);
            }
        }
        Ok(())
    }

    fn decode_cu_qp_delta(&mut self) -> Result<i32> {
        let mut prefix = 0u32;
        let mut inc = 0usize;
        while prefix < 5 && self.bin(CU_QP_DELTA + inc) != 0 {
            prefix += 1;
            inc = 1;
        }
        let mut value = prefix as i32;
        if prefix >= 5 {
            let mut suffix = 0i32;
            let mut k = 0u32;
            while k < 7 && self.bypass() != 0 {
                suffix += 1 << k;
                k += 1;
            }
            let mut bits = 0i32;
            let mut kk = k;
            while kk > 0 {
                kk -= 1;
                bits += (self.bypass() as i32) << kk;
            }
            value += suffix + bits;
        }
        if value != 0 && self.bypass() != 0 {
            value = -value;
        }
        Ok(value)
    }

    /// Truncated-unary value with every bin in one context (used for
    /// cu_chroma_qp_offset_idx, Table 9-48).
    fn read_trunc_unary_ctx(&mut self, cmax: u32, ctx: usize) -> u32 {
        let mut v = 0u32;
        while v < cmax && self.bin(ctx) != 0 {
            v += 1;
        }
        v
    }

    /// log2_res_scale_abs_plus1 for chroma component `c` (0 = Cb,
    /// 1 = Cr): truncated unary, cMax = 4, bin k in context
    /// RES_SCALE_ABS + 4*c + k (Tables 9-36/9-48).
    fn read_log2_res_scale(&mut self, c: usize) -> u32 {
        let mut v = 0u32;
        while v < 4 && self.bin(RES_SCALE_ABS + 4 * c + v as usize) != 0 {
            v += 1;
        }
        v
    }

    /// True when a transform unit codes two stacked chroma blocks (4:2:2).
    fn two_chroma_tbs(&self) -> bool {
        self.pic.sub_w == 2 && self.pic.sub_h == 1
    }

    fn chroma_predict(&mut self, x: usize, y: usize, log2_c: u32, mode: u8) {
        // 4:4:4 codes a mode per prediction block, so read the one that covers
        // this transform block instead of the coding unit default.
        let mode = if self.pic.chroma_format_idc == 3 {
            self.pic.info.intra_chroma[self.pic.info.index(x, y)]
        } else {
            mode
        };
        let (sx, sy) = (self.pic.shift_x(1), self.pic.shift_y(1));
        let (cx, cy, n) = (x >> sx, y >> sy, 1usize << log2_c);
        let halves = if self.two_chroma_tbs() { 2 } else { 1 };
        for c in 1..3 {
            for h in 0..halves {
                intra::predict(
                    &mut self.pic,
                    c,
                    cx,
                    cy + h * n,
                    n,
                    mode,
                    self.sps.strong_intra_smoothing,
                    self.sps.implicit_rdpcm && self.cu_transquant_bypass,
                    self.sps.log2_ctb,
                    self.sps.log2_min_tb,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn chroma_unit(
        &mut self,
        x: usize,
        y: usize,
        log2_c: u32,
        cbf_cb: u8,
        cbf_cr: u8,
        scan: u8,
        mode: u8,
        ccp: bool,
    ) -> Result<()> {
        let mode = if self.pic.chroma_format_idc == 3 {
            self.pic.info.intra_chroma[self.pic.info.index(x, y)]
        } else {
            mode
        };
        let (sx, sy) = (self.pic.shift_x(1), self.pic.shift_y(1));
        let (cx, cy, n) = (x >> sx, y >> sy, 1usize << log2_c);
        let intra = self.pred_mode == PRED_INTRA;
        let halves = if self.two_chroma_tbs() { 2 } else { 1 };
        // H.265 7.3.8.9 codes every half of one chroma component before moving
        // on to the next component, so 4:2:2 emits both Cb blocks first.
        for c in 1..3usize {
            // cross_comp_pred (7.3.8.12) precedes this component's
            // residual coding in the transform unit.
            if ccp {
                let log2r = self.read_log2_res_scale(c - 1);
                self.res_scale_val[c - 1] = if log2r == 0 {
                    0
                } else {
                    let mag = 1i32 << (log2r - 1);
                    if self.bin(RES_SCALE_SIGN + (c - 1)) != 0 {
                        -mag
                    } else {
                        mag
                    }
                };
            }
            let cbf = if c == 1 { cbf_cb } else { cbf_cr };
            for h in 0..halves {
                // 4:2:2 codes two chroma transform blocks stacked vertically.
                let ly = y + (h * n << sy);
                let cyy = cy + h * n;
                if intra {
                    intra::predict(
                        &mut self.pic,
                        c,
                        cx,
                        cyy,
                        n,
                        mode,
                        self.sps.strong_intra_smoothing,
                        self.sps.implicit_rdpcm && self.cu_transquant_bypass,
                        self.sps.log2_ctb,
                        self.sps.log2_min_tb,
                    );
                }
                if cbf & (1 << h) != 0 {
                    let qp = if c == 1 {
                        self.chroma_qp(1)
                    } else {
                        self.chroma_qp(2)
                    };
                    self.residual_block(x, ly, log2_c, c, scan, qp, intra.then_some(mode))?;
                } else if self.res_scale_val[c - 1] != 0 {
                    // The part predicted from luma does not need a coded block.
                    self.res_out[..n * n].fill(0);
                    self.add_residual(x, ly, log2_c, c);
                }
            }
        }
        Ok(())
    }

    fn residual_block(
        &mut self,
        x: usize,
        y: usize,
        log2_tb: u32,
        cidx: usize,
        scan: u8,
        qp: i32,
        intra_mode: Option<u8>,
    ) -> Result<()> {
        let qp_bd = 6 * (self.bit_depth(cidx) as i32 - 8);
        // H.265 8.6.3: the PPS lists override the SPS ones when present.
        let scaling = if self.sps.scaling_list_enabled {
            let list = self
                .pps
                .scaling_list
                .as_ref()
                .unwrap_or(&self.sps.scaling_list);
            let matrix_id = scaling_matrix_id(cidx, intra_mode.is_some());
            Some(list.matrix((log2_tb - 2) as usize, matrix_id))
        } else {
            None
        };
        let r = residual::decode(
            &mut self.cabac,
            &mut self.models,
            self.sps,
            self.pps,
            log2_tb,
            cidx,
            scan,
            qp + qp_bd,
            self.cu_transquant_bypass,
            intra_mode,
            scaling,
            &mut self.res_scratch,
        )?;
        if r.empty {
            return Ok(());
        }

        let n = 1usize << log2_tb;
        let bd = self.bit_depth(cidx);
        // Reused output scratch: no allocation and no full-buffer clear per
        // transform block.
        // Untransformed 4x4 intra blocks are turned by half a circle (8.6.2).
        if self.sps.transform_skip_rotation
            && log2_tb == 2
            && intra_mode.is_some()
            && (r.transform_skip || self.cu_transquant_bypass)
        {
            self.res_scratch[..16].reverse();
        }
        let res = &mut self.res_out[..n * n];
        if self.cu_transquant_bypass {
            // H.265 8.6.2: with cu_transquant_bypass_flag the coded levels
            // are the residual samples themselves.
            res.copy_from_slice(&self.res_scratch[..n * n]);
        } else if r.transform_skip {
            // H.265 8.6.4: the transform is skipped, so the dequantised
            // coefficients are shifted straight into the residual domain.
            let bd_shift = (20 - bd as i32).max(0);
            let ts_shift = 5 + log2_tb as i32;
            let rnd = 1i32 << (bd_shift - 1);
            for i in 0..n * n {
                let c = (self.res_scratch[i] as i32).wrapping_shl(ts_shift as u32);
                res[i] = c.wrapping_add(rnd) >> bd_shift;
            }
        } else if cidx == 0 && log2_tb == 2 && self.pred_mode == PRED_INTRA {
            res.fill(0);
            transform::idst4_add(&self.res_scratch[..n * n], bd, res);
        } else {
            res.fill(0);
            transform::idct_add(&self.res_scratch[..n * n], n, bd, res);
        }
        if crate::trace::enabled("OC_TRACE") {
            eprintln!(
                "tb ({},{}) log2 {} cidx {} qp {} c0 {} res0 {}",
                x, y, log2_tb, cidx, qp, self.res_scratch[0], res[0]
            );
        }
        if crate::trace::enabled("OC_CTRACE") {
            let mut s = String::new();
            for j in 0..n {
                for i in 0..n {
                    s.push_str(&format!("{} ", self.res_scratch[j * n + i]));
                }
                s.push('\n');
            }
            eprintln!("coeff c{} xy{}:{} log2 {} qp {}\n{}", cidx, x, y, log2_tb, qp, s);
        }
        match r.rdpcm {
            Some(residual::Rdpcm::Horizontal) => {
                for row in res.chunks_exact_mut(n) {
                    for i in 1..n {
                        row[i] += row[i - 1];
                    }
                }
            }
            Some(residual::Rdpcm::Vertical) => {
                for i in n..n * n {
                    res[i] += res[i - n];
                }
            }
            None => {}
        }
        if cidx == 0 && self.pps.cross_component_prediction_enabled {
            self.luma_res[..n * n].copy_from_slice(res);
        }
        self.add_residual(x, y, log2_tb, cidx);
        Ok(())
    }

    /// Adds the residual in `res_out` to the prediction of one block, whose
    /// luma position is `(x, y)`, after the cross-component part (8.6.6).
    fn add_residual(&mut self, x: usize, y: usize, log2_tb: u32, cidx: usize) {
        let n = 1usize << log2_tb;
        let bd = self.bit_depth(cidx);
        let res = &mut self.res_out[..n * n];
        // Nonzero only in 4:4:4 units with a coded luma block, which has the
        // size and position of this one.
        let scale = if cidx == 0 { 0 } else { self.res_scale_val[cidx - 1] };
        if scale != 0 {
            let bd_y = self.sps.bit_depth_luma;
            for (r, &luma) in res.iter_mut().zip(&self.luma_res) {
                *r += (scale * ((luma << bd) >> bd_y)) >> 3;
            }
        }
        let (px, py) = (x >> self.pic.shift_x(cidx), y >> self.pic.shift_y(cidx));
        let max = (1i32 << bd) - 1;
        let (pw, ph) = {
            let p = self.pic.plane(cidx);
            (p.width, p.height)
        };
        let top = self.pic.first_row_of(cidx);
        let plane = self.pic.plane_mut(cidx);
        if crate::trace::enabled("OC_PRED") && cidx == 0 && px == 0 && py == 0 {
            eprintln!(
                "PREADD log2 {} mode {} part {} predrow {:?}",
                log2_tb,
                self.pred_mode,
                self.part,
                (0..n).map(|i| plane.get(px + i, py)).collect::<Vec<_>>()
            );
        }
        for j in 0..n {
            if py + j >= ph {
                break;
            }
            let src = &res[j * n..j * n + n];
            if px + n <= pw {
                let base = (py + j - top) * pw + px;
                // Row at a time, so the add runs over a contiguous slice
                // instead of a bounds checked read and write per sample.
                add_residual_row(&mut plane.data[base..base + n], src, max);
            } else {
                for i in 0..n {
                    if px + i >= pw {
                        break;
                    }
                    let v = plane.get(px + i, py + j - top) as i32 + src[i];
                    plane.set(px + i, py + j - top, v.clamp(0, max) as u16);
                }
            }
            if crate::trace::enabled("OC_WATCH") && px <= 7 && 7 < px + n && py + j == 0 {
                eprintln!("MARK add (7,0) c{} = {} ptr {:p}", cidx, plane.get(7, 0), plane.data.as_ptr());
            }
        }
        if crate::trace::enabled("OC_RECO") {
            for j in 0..n {
                let mut s = String::new();
                for i in 0..n {
                    s.push_str(&format!("*{:03x} ", plane.get(px + i, py + j)));
                }
                eprintln!("RECO-{:3}-{:3}-{} {}", px, py + j, cidx, s);
            }
        }
    }

    #[allow(dead_code)]
    fn unused_part(&self) -> u8 {
        self.part
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The order count continues from the previous picture of the lowest
    /// sub-layer that others may refer to, and from no other (8.3.1).
    #[test]
    fn picture_order_count_ignores_discardable_pictures() {
        let sps = Sps { log2_max_poc_lsb: 4, ..Sps::default() };
        let mut decoder = Decoder::new();
        let mut poc = |nal_unit_type: u8, temporal_id: u8, poc_lsb: u32, reset: bool| {
            let nal = [nal_unit_type << 1, temporal_id + 1];
            let header = NalHeader::parse(&nal).unwrap();
            let slice = SliceHeader { poc_lsb, ..test_slice_header() };
            decoder.compute_poc(&header, &slice, &sps, reset)
        };
        assert_eq!(poc(19, 0, 0, true), 0);
        assert_eq!(poc(1, 0, 7, false), 7);
        // A sub-layer non-reference picture, a leading picture and one of a
        // higher sub-layer, each of which would move the reference past 16.
        assert_eq!(poc(0, 0, 14, false), 14);
        assert_eq!(poc(9, 0, 14, false), 14);
        assert_eq!(poc(1, 1, 14, false), 14);
        assert_eq!(poc(1, 0, 1, false), 1);
        assert_eq!(poc(1, 0, 8, false), 8);
        assert_eq!(poc(1, 0, 0, false), 16);
    }

    #[test]
    fn long_term_pictures_match_by_low_bits_unless_the_cycle_is_sent() {
        let sps = Sps { log2_max_poc_lsb: 4, ..Sps::default() };
        let mut lt = crate::slice_header::LongTermRef { poc_lsb: 3, used: true, ..Default::default() };
        let set = |lt: &crate::slice_header::LongTermRef| {
            let slice =
                SliceHeader { poc_lsb: 5, long_term_refs: vec![lt.clone()], ..test_slice_header() };
            reference_set(&slice, &sps, 37).pop().unwrap()
        };
        let entry = set(&lt);
        assert!(entry.matches(3) && entry.matches(19) && entry.matches(35) && !entry.matches(4));
        (lt.msb_present, lt.delta_poc_msb_cycle) = (true, 1);
        let entry = set(&lt);
        assert!(entry.matches(19) && !entry.matches(3) && !entry.matches(35));
    }

    /// A long term entry can name the order count of the current picture
    /// itself, which must not make the picture wait for its own rows.
    #[test]
    fn a_picture_is_never_its_own_reference() {
        let sps = Sps { log2_max_poc_lsb: 4, ..Sps::default() };
        let format = Format { width: 16, height: 16, bit_depth: [8, 8], chroma_format_idc: 1 };
        let frame = |poc| Arc::new(Frame::new(format, poc, [0, 0, 16, 16], 4, &Arc::default()));
        let (older, own) = (frame(4), frame(5));
        let lt = |poc_lsb| crate::slice_header::LongTermRef { poc_lsb, used: true, ..Default::default() };
        let slice = SliceHeader {
            slice_type: SliceType::P,
            poc_lsb: 5,
            num_ref_idx_l0: 2,
            long_term_refs: vec![lt(4), lt(5)],
            ..test_slice_header()
        };
        let lists = build_ref_lists(&other_frames(&[older, own.clone()], &own), &slice, &sps, 5);
        let found: Vec<_> = lists.frames[0].iter().map(|f| f.as_ref().map(|f| f.poc)).collect();
        assert_eq!(found, [Some(4), None]);
    }

    fn test_slice_header() -> SliceHeader {
        let nal = [0x02, 0x01, 0x65, 0x80];
        let pps = Pps { dependent_slice_segments_enabled: true, ..Pps::default() };
        SliceHeader::parse(&nal, &Sps::default(), &pps, 20).unwrap()
    }
}
