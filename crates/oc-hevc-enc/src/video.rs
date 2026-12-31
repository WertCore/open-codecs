//! Encoder for whole videos, built for speed.
//!
//! [`crate::SequenceEncoder`] tries out many ways to code each block; this one
//! decides quickly, works on several rows of a picture at a time (wavefronts,
//! H.265 9.3.1), and takes pictures of any size. Pictures use the one before
//! them, in blocks of 32 or 16 with vectors of quarter samples, or intra
//! prediction, and are deblocked. Keyframes come at a regular distance.
//!
//! Each row of coding tree blocks belongs to one thread. What the row below
//! needs of it goes through atomics: the samples of its last line, and a word
//! per 8x8 cell with the vector and the kind of block, which also is all that
//! the deblocking filter looks at afterwards.

use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::{Condvar, Mutex};

use oc_bitstream::BitWriter;
use oc_hevc::contexts::*;
use oc_hevc::residual::{last_sig_ctx, scan_order, CTX_IDX_MAP, SCAN_DIAG, SCAN_HORIZ, SCAN_VERT};
use oc_hevc::transform::{add_to_picture, dequantize, Coefficients, Kind};

use crate::cabac::Cabac;
use crate::{Error, Result};

const CTB: usize = 32;
/// Samples around a reference picture that vectors can point to.
const PAD: usize = 80;

/// What to encode.
#[derive(Clone, Debug)]
pub struct VideoConfig {
    /// Any even size from 16 to 8192.
    pub width: usize,
    pub height: usize,
    /// Quality, from 0 (best) to 51. Pictures between keyframes use one more.
    pub qp: i32,
    /// Pictures from one keyframe to the next.
    pub keyframe_interval: usize,
    /// Pictures per second, for the level; it changes nothing else.
    pub fps: f64,
    /// Primaries, transfer and matrix as in H.273, in limited range.
    pub color: Option<[u8; 3]>,
    /// 0 for one per core, up to eight.
    pub threads: usize,
}

/// A coded picture.
#[derive(Clone, Debug)]
pub struct EncodedFrame {
    /// One NAL unit, without start code or length.
    pub nal: Vec<u8>,
    /// Whether decoding can start here.
    pub keyframe: bool,
}

/// Takes pictures in order and gives each back coded, without delay.
pub struct VideoEncoder {
    config: VideoConfig,
    /// Coded size, of whole blocks of 16.
    width: usize,
    height: usize,
    threads: usize,
    /// Of keyframes; the parameter sets have the one from the start.
    qp: i32,
    frames: usize,
    source: [Plane; 3],
    current: [Plane; 3],
    reference: [Plane; 3],
    info: Info,
    /// The vectors of the picture before, as a start for the search.
    previous: Vec<u64>,
}

/// Samples with [`PAD`] more on each side.
#[derive(Clone, Default)]
struct Plane {
    data: Vec<u8>,
    width: usize,
    height: usize,
    stride: usize,
}

impl Plane {
    fn new(width: usize, height: usize) -> Plane {
        let stride = width + 2 * PAD;
        Plane { data: vec![128; stride * (height + 2 * PAD)], width, height, stride }
    }

    #[inline(always)]
    fn at(&self, x: isize, y: isize) -> usize {
        ((y + PAD as isize) * self.stride as isize + x + PAD as isize) as usize
    }

    /// Repeats the samples at the edges outwards.
    fn extend(&mut self) {
        for y in 0..self.height {
            let row = &mut self.data[(y + PAD) * self.stride..][..self.stride];
            let (first, last) = (row[PAD], row[PAD + self.width - 1]);
            row[..PAD].fill(first);
            row[PAD + self.width..].fill(last);
        }
        let (top, bottom) = (PAD * self.stride, (PAD + self.height - 1) * self.stride);
        for y in 0..PAD {
            self.data.copy_within(top..top + self.stride, y * self.stride);
            self.data.copy_within(bottom..bottom + self.stride, bottom + (y + 1) * self.stride);
        }
    }
}

// The word of an 8x8 cell.
const INTRA: u64 = 1 << 32;
const INTER: u64 = 1 << 33;
const SKIPPED: u64 = 1 << 34;
/// The transform block has luma coefficients.
const CODED: u64 = 1 << 35;
/// The coding block has 32 and not 16 samples.
const LARGE: u64 = 1 << 36;
/// A transform block begins at the left or upper edge.
const LEFT_EDGE: u64 = 1 << 37;
const TOP_EDGE: u64 = 1 << 38;
const MODE_SHIFT: u32 = 40;

type Mv = [i16; 2];

fn pack(mv: Mv) -> u64 {
    mv[0] as u16 as u64 | (mv[1] as u16 as u64) << 16
}

fn unpack(cell: u64) -> Mv {
    [cell as u16 as i16, (cell >> 16) as u16 as i16]
}

/// What rows of a picture know of each other.
struct Info {
    /// Cells across.
    cells_w: usize,
    cells: Vec<AtomicU64>,
    /// The last line of each row of coding tree blocks, per component.
    lines: [Vec<AtomicU8>; 3],
    line_w: [usize; 3],
    /// Finished coding tree blocks of each row.
    progress: Vec<AtomicUsize>,
    /// Threads that sleep until another row is further.
    sleeping: AtomicUsize,
    sleep: Mutex<()>,
    wake: Condvar,
    /// Context models after the second block of each row.
    models: Vec<Mutex<Option<[oc_hevc::cabac::ContextModel; NUM_CONTEXTS]>>>,
}

impl Info {
    fn new(width: usize, height: usize) -> Info {
        let rows = height.div_ceil(CTB);
        let line_w = [width, width / 2, width / 2];
        Info {
            cells_w: width / 8,
            cells: (0..width / 8 * (height / 8)).map(|_| AtomicU64::new(0)).collect(),
            lines: line_w.map(|w| (0..w * rows).map(|_| AtomicU8::new(0)).collect()),
            line_w,
            progress: (0..rows).map(|_| AtomicUsize::new(0)).collect(),
            sleeping: AtomicUsize::new(0),
            sleep: Mutex::new(()),
            wake: Condvar::new(),
            models: (0..rows).map(|_| Mutex::new(None)).collect(),
        }
    }

    /// Returns when `done` blocks of a row are finished.
    fn wait_for(&self, row: usize, done: usize) {
        let ready = |order| self.progress[row].load(order) >= done;
        for _ in 0..200 {
            if ready(Acquire) {
                return;
            }
            std::hint::spin_loop();
        }
        // Both sides write, then read: either this sees the progress, or
        // `advance` sees that somebody sleeps.
        self.sleeping.fetch_add(1, SeqCst);
        let mut guard = self.sleep.lock().unwrap();
        while !ready(SeqCst) {
            guard = self.wake.wait(guard).unwrap();
        }
        drop(guard);
        self.sleeping.fetch_sub(1, SeqCst);
    }

    fn advance(&self, row: usize, done: usize) {
        self.progress[row].store(done, SeqCst);
        if self.sleeping.load(SeqCst) > 0 {
            drop(self.sleep.lock().unwrap());
            self.wake.notify_all();
        }
    }

    #[inline(always)]
    fn cell(&self, x: usize, y: usize) -> u64 {
        self.cells[y / 8 * self.cells_w + x / 8].load(Relaxed)
    }

    fn set(&self, x: usize, y: usize, size: usize, value: u64) {
        for cy in y / 8..(y + size) / 8 {
            for cell in &self.cells[cy * self.cells_w + x / 8..][..size / 8] {
                cell.store(value, Relaxed);
            }
        }
    }

    fn mark(&self, x: usize, y: usize, size: usize, bits: u64) {
        for cy in y / 8..(y + size) / 8 {
            for cx in x / 8..(x + size) / 8 {
                let edges = if cx == x / 8 { LEFT_EDGE } else { 0 } | if cy == y / 8 { TOP_EDGE } else { 0 };
                self.cells[cy * self.cells_w + cx].fetch_or(bits | edges, Relaxed);
            }
        }
    }
}

impl VideoEncoder {
    pub fn new(config: VideoConfig) -> Result<VideoEncoder> {
        let fits = |v: usize| v % 2 == 0 && (16..=8192).contains(&v);
        if !fits(config.width) || !fits(config.height) {
            return Err(Error::InvalidSize);
        }
        if !(0..=50).contains(&config.qp) {
            return Err(Error::InvalidQp);
        }
        let (width, height) = (config.width.next_multiple_of(16), config.height.next_multiple_of(16));
        let planes = || [Plane::new(width, height), Plane::new(width / 2, height / 2), Plane::new(width / 2, height / 2)];
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
        Ok(VideoEncoder {
            threads: if config.threads == 0 { cores } else { config.threads.min(16) },
            qp: config.qp,
            frames: 0,
            source: planes(),
            current: planes(),
            reference: planes(),
            info: Info::new(width, height),
            previous: vec![0; width / 8 * (height / 8)],
            width,
            height,
            config,
        })
    }

    /// Changes the quality from the next picture on, as to keep to a rate.
    pub fn set_qp(&mut self, qp: i32) {
        self.qp = qp.clamp(0, 50);
    }

    /// The VPS, SPS and PPS, without start codes.
    pub fn parameter_sets(&self) -> [Vec<u8>; 3] {
        [self.vps(), self.sps(), self.pps()]
    }

    /// Codes the next picture, 4:2:0 with 8 bits: luma, Cb and Cr one after the
    /// other, without gaps.
    pub fn encode(&mut self, yuv: &[u8]) -> Result<EncodedFrame> {
        let (w, h) = (self.config.width, self.config.height);
        if yuv.len() < w * h * 3 / 2 {
            return Err(Error::InputTooShort);
        }
        let (luma, chroma) = yuv.split_at(w * h);
        let (cb, cr) = chroma.split_at(w * h / 4);
        for (plane, (from, w, h)) in
            self.source.iter_mut().zip([(luma, w, h), (cb, w / 2, h / 2), (cr, w / 2, h / 2)])
        {
            // What is only there to fill the last blocks repeats the edge.
            for y in 0..plane.height {
                let at = plane.at(0, y as isize);
                let row = &mut plane.data[at..at + plane.width];
                let from = &from[y.min(h - 1) * w..][..w];
                row[..w].copy_from_slice(from);
                row[w..].fill(from[w - 1]);
            }
        }
        let since_key = self.frames % self.config.keyframe_interval.max(1);
        self.frames += 1;
        let keyframe = since_key == 0;
        let qp = self.qp + !keyframe as i32;
        let rows = self.code_picture(keyframe, qp);
        let nal = slice_nal(keyframe, since_key as u32, qp - self.config.qp, &rows);
        for plane in &mut self.current {
            plane.extend();
        }
        std::mem::swap(&mut self.current, &mut self.reference);
        for (to, from) in self.previous.iter_mut().zip(&self.info.cells) {
            *to = from.load(Relaxed);
        }
        Ok(EncodedFrame { nal, keyframe })
    }

    /// The picture that a decoder shows for the last one that was coded, in the
    /// layout of the input.
    pub fn reconstruction(&self) -> Vec<u8> {
        let (w, h) = (self.config.width, self.config.height);
        let mut out = Vec::with_capacity(w * h * 3 / 2);
        for (plane, (w, h)) in self.reference.iter().zip([(w, h), (w / 2, h / 2), (w / 2, h / 2)]) {
            for y in 0..h {
                out.extend_from_slice(&plane.data[plane.at(0, y as isize)..][..w]);
            }
        }
        out
    }

    /// Codes all rows and filters the result. Returns the data of each row.
    fn code_picture(&mut self, keyframe: bool, qp: i32) -> Vec<Vec<u8>> {
        let rows = self.height.div_ceil(CTB);
        for progress in &self.info.progress {
            progress.store(0, Relaxed);
        }
        for cell in &self.info.cells {
            cell.store(0, Relaxed);
        }
        let shared = Shared {
            width: self.width,
            height: self.height,
            keyframe,
            qp,
            qp_c: chroma_qp(qp),
            // The usual worth of a bit in absolute differences.
            lambda: (0.57 * 2f32.powf((qp - 12) as f32 / 3.0)).sqrt(),
            source: &self.source,
            reference: &self.reference,
            previous: &self.previous,
            info: &self.info,
        };
        // The part of the picture that each row writes to.
        let strides = [0, 1, 2].map(|c| self.current[c].stride);
        let [y, u, v] = &mut self.current;
        let mut parts: Vec<_> = split_rows(y, CTB)
            .zip(split_rows(u, CTB / 2))
            .zip(split_rows(v, CTB / 2))
            .map(|((y, u), v)| Mutex::new(Some([y, u, v])))
            .collect();
        let results: Vec<_> = (0..rows).map(|_| Mutex::new(Vec::new())).collect();
        let next = AtomicUsize::new(0);
        let work = || loop {
            let row = next.fetch_add(1, Relaxed);
            let Some(part) = parts.get(row) else { break };
            let part = part.lock().unwrap().take().expect("each row is taken once");
            *results[row].lock().unwrap() = Row::new(&shared, row, part, strides).code();
        };
        let threads = self.threads.min(rows);
        std::thread::scope(|scope| {
            for _ in 1..threads {
                scope.spawn(work);
            }
            work();
        });
        parts.clear();
        for (c, plane) in self.current.iter_mut().enumerate() {
            deblock(plane, c, &self.info, if c == 0 { qp } else { chroma_qp(qp) }, threads);
        }
        results.into_iter().map(|data| data.into_inner().unwrap()).collect()
    }

    fn profile(&self, w: &mut BitWriter) {
        w.u(0, 2); // general_profile_space
        w.flag(false); // general_tier_flag
        w.u(1, 5); // general_profile_idc: Main
        w.u(0x6000_0000, 32); // compatible with Main and Main 10
        w.u(0b1011, 4); // progressive, no interlace, not packed, frames only
        w.u(0, 32);
        w.u(0, 12);
        w.u(self.level(), 8);
    }

    /// The lowest level with room for the size and rate (A.4.2).
    fn level(&self) -> u32 {
        let samples = (self.width * self.height) as f64;
        let rate = samples * self.config.fps.clamp(1.0, 960.0);
        const LEVELS: [(u32, f64, f64); 13] = [
            (30, 36_864.0, 552_960.0),
            (60, 122_880.0, 3_686_400.0),
            (63, 245_760.0, 7_372_800.0),
            (90, 552_960.0, 16_588_800.0),
            (93, 983_040.0, 33_177_600.0),
            (120, 2_228_224.0, 66_846_720.0),
            (123, 2_228_224.0, 133_693_440.0),
            (150, 8_912_896.0, 267_386_880.0),
            (153, 8_912_896.0, 534_773_760.0),
            (156, 8_912_896.0, 1_069_547_520.0),
            (180, 35_651_584.0, 1_069_547_520.0),
            (183, 35_651_584.0, 2_139_095_040.0),
            (186, 35_651_584.0, 4_278_190_080.0),
        ];
        let longest = self.width.max(self.height) as f64;
        LEVELS
            .iter()
            .find(|(_, size, speed)| samples <= *size && longest <= (8.0 * size).sqrt() && rate <= *speed)
            .map_or(186, |level| level.0)
    }

    fn vps(&self) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.u(0, 4); // vps_video_parameter_set_id
        w.u(0b11, 2); // base layer internal and available
        w.u(0, 6); // vps_max_layers_minus1
        w.u(0, 3); // vps_max_sub_layers_minus1
        w.flag(true); // vps_temporal_id_nesting_flag
        w.u(0xffff, 16);
        self.profile(&mut w);
        w.flag(false); // vps_sub_layer_ordering_info_present_flag
        w.ue(1); // vps_max_dec_pic_buffering_minus1
        w.ue(0); // vps_max_num_reorder_pics
        w.ue(0); // vps_max_latency_increase_plus1
        w.u(0, 6); // vps_max_layer_id
        w.ue(0); // vps_num_layer_sets_minus1
        w.flag(false); // vps_timing_info_present_flag
        w.flag(false); // vps_extension_flag
        nal(32, w)
    }

    fn sps(&self) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.u(0, 4); // sps_video_parameter_set_id
        w.u(0, 3); // sps_max_sub_layers_minus1
        w.flag(true); // sps_temporal_id_nesting_flag
        self.profile(&mut w);
        w.ue(0); // sps_seq_parameter_set_id
        w.ue(1); // chroma_format_idc
        w.ue(self.width as u32);
        w.ue(self.height as u32);
        let extra = (self.width - self.config.width, self.height - self.config.height);
        w.flag(extra != (0, 0)); // conformance_window_flag
        if extra != (0, 0) {
            w.ue(0);
            w.ue(extra.0 as u32 / 2);
            w.ue(0);
            w.ue(extra.1 as u32 / 2);
        }
        w.ue(0); // bit_depth_luma_minus8
        w.ue(0); // bit_depth_chroma_minus8
        w.ue(4); // log2_max_pic_order_cnt_lsb_minus4
        w.flag(false); // sps_sub_layer_ordering_info_present_flag
        w.ue(1); // sps_max_dec_pic_buffering_minus1
        w.ue(0); // sps_max_num_reorder_pics
        w.ue(0); // sps_max_latency_increase_plus1
        w.ue(1); // log2_min_luma_coding_block_size_minus3: 16
        w.ue(1); // log2_diff_max_min_luma_coding_block_size: 32
        w.ue(0); // log2_min_luma_transform_block_size_minus2: 4
        w.ue(3); // log2_diff_max_min_luma_transform_block_size: 32
        w.ue(0); // max_transform_hierarchy_depth_inter
        w.ue(1); // max_transform_hierarchy_depth_intra
        w.flag(false); // scaling_list_enabled_flag
        w.flag(false); // amp_enabled_flag
        w.flag(false); // sample_adaptive_offset_enabled_flag
        w.flag(false); // pcm_enabled_flag
        w.ue(1); // num_short_term_ref_pic_sets: the picture before
        w.ue(1); // num_negative_pics
        w.ue(0); // num_positive_pics
        w.ue(0); // delta_poc_s0_minus1
        w.flag(true); // used_by_curr_pic_s0_flag
        w.flag(false); // long_term_ref_pics_present_flag
        w.flag(false); // sps_temporal_mvp_enabled_flag
        w.flag(false); // strong_intra_smoothing_enabled_flag
        w.flag(self.config.color.is_some()); // vui_parameters_present_flag
        if let Some(color) = self.config.color {
            w.flag(false); // aspect_ratio_info_present_flag
            w.flag(false); // overscan_info_present_flag
            w.flag(true); // video_signal_type_present_flag
            w.u(5, 3); // video_format: unspecified
            w.flag(false); // video_full_range_flag
            w.flag(true); // colour_description_present_flag
            for code in color {
                w.u(code as u32, 8);
            }
            w.flag(false); // chroma_loc_info_present_flag
            w.u(0, 3); // neutral_chroma, field_seq, frame_field_info
            w.flag(false); // default_display_window_flag
            w.flag(false); // vui_timing_info_present_flag
            w.flag(false); // bitstream_restriction_flag
        }
        w.flag(false); // sps_extension_present_flag
        nal(33, w)
    }

    fn pps(&self) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.ue(0); // pps_pic_parameter_set_id
        w.ue(0); // pps_seq_parameter_set_id
        w.flag(false); // dependent_slice_segments_enabled_flag
        w.flag(false); // output_flag_present_flag
        w.u(0, 3); // num_extra_slice_header_bits
        w.flag(false); // sign_data_hiding_enabled_flag
        w.flag(false); // cabac_init_present_flag
        w.ue(0); // num_ref_idx_l0_default_active_minus1
        w.ue(0); // num_ref_idx_l1_default_active_minus1
        w.se(self.config.qp - 26); // init_qp_minus26
        w.flag(false); // constrained_intra_pred_flag
        w.flag(false); // transform_skip_enabled_flag
        w.flag(false); // cu_qp_delta_enabled_flag
        w.se(0); // pps_cb_qp_offset
        w.se(0); // pps_cr_qp_offset
        w.flag(false); // pps_slice_chroma_qp_offsets_present_flag
        w.flag(false); // weighted_pred_flag
        w.flag(false); // weighted_bipred_flag
        w.flag(false); // transquant_bypass_enabled_flag
        w.flag(false); // tiles_enabled_flag
        w.flag(true); // entropy_coding_sync_enabled_flag
        w.flag(false); // pps_loop_filter_across_slices_enabled_flag
        w.flag(false); // deblocking_filter_control_present_flag
        w.flag(false); // pps_scaling_list_data_present_flag
        w.flag(false); // lists_modification_present_flag
        w.ue(0); // log2_parallel_merge_level_minus2
        w.flag(false); // slice_segment_header_extension_present_flag
        w.flag(false); // pps_extension_present_flag
        nal(34, w)
    }
}

fn nal(kind: u8, mut w: BitWriter) -> Vec<u8> {
    w.trailing();
    let mut out = vec![kind << 1, 1];
    out.extend_from_slice(&oc_bitstream::rbsp::rbsp_to_ebsp(&w.into_bytes()));
    out
}

/// One slice with the data of all rows.
fn slice_nal(keyframe: bool, poc: u32, qp_delta: i32, rows: &[Vec<u8>]) -> Vec<u8> {
    // Emulation prevention counts in the entry points. The data of a row ends
    // with a byte that is not zero, so each can be escaped for itself.
    let rows: Vec<Vec<u8>> = rows.iter().map(|row| oc_bitstream::rbsp::rbsp_to_ebsp(row)).collect();
    let mut w = BitWriter::new();
    w.flag(true); // first_slice_segment_in_pic_flag
    if keyframe {
        w.flag(false); // no_output_of_prior_pics_flag
    }
    w.ue(0); // slice_pic_parameter_set_id
    w.ue(if keyframe { 2 } else { 1 }); // slice_type
    if !keyframe {
        w.u(poc & 0xff, 8); // slice_pic_order_cnt_lsb
        w.flag(true); // short_term_ref_pic_set_sps_flag
        w.flag(false); // num_ref_idx_active_override_flag
        w.ue(3); // five_minus_max_num_merge_cand: 2
    }
    w.se(qp_delta);
    let entries = &rows[..rows.len() - 1];
    w.ue(entries.len() as u32); // num_entry_point_offsets
    if let Some(longest) = entries.iter().map(Vec::len).max() {
        let bits = (32 - (longest as u32 - 1).leading_zeros()).max(1);
        w.ue(bits - 1); // offset_len_minus1
        for row in entries {
            w.u(row.len() as u32 - 1, bits);
        }
    }
    let mut out = nal(if keyframe { 19 } else { 1 }, w);
    out.extend(rows.into_iter().flatten());
    out
}

fn split_rows(plane: &mut Plane, height: usize) -> impl Iterator<Item = &mut [u8]> {
    let (stride, rows) = (plane.stride, plane.height);
    plane.data[PAD * stride..(PAD + rows) * stride].chunks_mut(height * stride)
}

fn chroma_qp(qp: i32) -> i32 {
    const TABLE: [i32; 13] = [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37];
    match qp {
        ..=29 => qp,
        30..=42 => TABLE[qp as usize - 30],
        _ => qp - 6,
    }
}

/// The same for all rows of a picture.
struct Shared<'a> {
    width: usize,
    height: usize,
    keyframe: bool,
    qp: i32,
    qp_c: i32,
    lambda: f32,
    source: &'a [Plane; 3],
    reference: &'a [Plane; 3],
    previous: &'a [u64],
    info: &'a Info,
}

/// Codes one row of coding tree blocks.
struct Row<'a> {
    s: &'a Shared<'a>,
    row: usize,
    /// Luma line at which the row begins.
    top: usize,
    /// Its part of the picture, with the padding at the sides.
    part: [&'a mut [u8]; 3],
    strides: [usize; 3],
    cabac: Cabac,
    levels: [i16; 1024],
}

/// The coefficients of a block, quantised, in raster order.
struct Levels {
    data: [i16; 1024],
    any: bool,
}

impl<'a> Row<'a> {
    fn new(s: &'a Shared<'a>, row: usize, part: [&'a mut [u8]; 3], strides: [usize; 3]) -> Self {
        let models = init_contexts(if s.keyframe { 0 } else { 1 }, s.qp);
        Row { s, row, top: row * CTB, part, strides, cabac: Cabac::new(models), levels: [0; 1024] }
    }

    fn code(mut self) -> Vec<u8> {
        let info = self.s.info;
        let cols = self.s.width.div_ceil(CTB);
        for col in 0..cols {
            if self.row > 0 {
                let needed = (col + 2).min(cols);
                info.wait_for(self.row - 1, needed);
                if col == 0 && cols > 1 {
                    if let Some(models) = info.models[self.row - 1].lock().unwrap().take() {
                        self.cabac.models = models;
                    }
                }
            }
            self.tree(col * CTB);
            let last = col + 1 == cols;
            self.cabac.terminate(last && self.top + CTB >= self.s.height); // end_of_slice_segment_flag
            if col == 1 {
                *info.models[self.row].lock().unwrap() = Some(self.cabac.models);
            }
            self.publish(col * CTB);
            info.advance(self.row, col + 1);
        }
        if self.top + CTB < self.s.height {
            self.cabac.terminate(true); // end_of_subset_one_bit
        }
        self.cabac.finish()
    }

    /// Hands the last line of a coding tree block to the row below.
    fn publish(&self, x: usize) {
        if self.top + CTB >= self.s.height {
            return;
        }
        for c in 0..3 {
            let sub = (c > 0) as usize;
            let (x, size) = (x >> sub, CTB >> sub);
            let width = self.s.info.line_w[c];
            let line = &self.s.info.lines[c][self.row * width..][..width];
            let end = (x + size).min(width);
            let from = &self.part[c][(size - 1) * self.strides[c] + PAD + x..];
            for (to, &v) in line[x..end].iter().zip(from) {
                to.store(v, Relaxed);
            }
        }
    }

    /// Whether the block at (x, y) is decoded before the one at (cx, cy).
    fn available(&self, cx: usize, cy: usize, x: isize, y: isize) -> bool {
        if x < 0 || y < 0 || x as usize >= self.s.width || y as usize >= self.s.height {
            return false;
        }
        let (x, y) = (x as usize, y as usize);
        let bottom = self.top + CTB;
        if y >= bottom {
            return false;
        }
        if y < self.top {
            return x / CTB <= cx / CTB + 1;
        }
        if x / CTB != cx / CTB {
            return x < cx;
        }
        // In the order of the quadtree.
        let order = |x: usize, y: usize| {
            let (x, y) = (x % CTB / 8, y % CTB / 8);
            (x & 1) | (y & 1) << 1 | (x & 2) << 1 | (y & 2) << 2
        };
        order(x, y) < order(cx, cy)
    }

    /// The cell at (x, y) if it is decoded before the block at (cx, cy).
    fn neighbour(&self, cx: usize, cy: usize, x: isize, y: isize) -> Option<u64> {
        self.available(cx, cy, x, y).then(|| self.s.info.cell(x as usize, y as usize))
    }

    fn tree(&mut self, x: usize) {
        let y = self.top;
        let fits = x + CTB <= self.s.width && y + CTB <= self.s.height;
        let choice = if fits { self.choose_size(x, y) } else { None };
        if fits {
            let deeper = |cell: Option<u64>| cell.is_some_and(|cell| cell & LARGE == 0) as usize;
            let left = deeper(self.neighbour(x, y, x as isize - 1, y as isize));
            let above = deeper(self.neighbour(x, y, x as isize, y as isize - 1));
            self.cabac.bin(SPLIT_CU + left + above, choice.is_none());
        }
        match choice {
            Some(Choice::Inter(mv)) => self.inter_block(x, y, 32, mv),
            Some(Choice::Intra) => self.intra_block(x, y, 32),
            None => {
                for (dx, dy) in [(0, 0), (16, 0), (0, 16), (16, 16)] {
                    let (x, y) = (x + dx, y + dy);
                    if x < self.s.width && y < self.s.height {
                        self.small_block(x, y);
                    }
                }
            }
        }
    }

    /// Whether to code 32x32 samples as one block, and how, or as four.
    fn choose_size(&mut self, x: usize, y: usize) -> Option<Choice> {
        let source = &self.s.source[0];
        if self.s.keyframe {
            // Flat areas, by how much each quarter differs from its mean.
            let quarters = [(0, 0), (16, 0), (0, 16), (16, 16)];
            let busy = quarters.iter().any(|(dx, dy)| activity(source, x + dx, y + dy) > 16 * 16 * 3 / 2);
            return if busy { None } else { Some(Choice::Intra) };
        }
        let (mv, cost) = self.search::<32>(x, y);
        // Four blocks pay when their parts move apart.
        let mut parts = 0.0;
        for (dx, dy) in [(0, 0), (16, 0), (0, 16), (16, 16)] {
            let (part, sad) = self.search_whole::<16>(x + dx, y + dy, mv);
            let own = (part[0] - mv[0]).unsigned_abs().max((part[1] - mv[1]).unsigned_abs());
            parts += sad as f32 + self.s.lambda * if own > 4 { 14.0 } else { 6.0 };
        }
        let texture = (0..4).map(|i| activity(source, x + i % 2 * 16, y + i / 2 * 16)).sum::<u32>();
        if parts + self.s.lambda * 4.0 < cost || cost > texture as f32 {
            return None;
        }
        Some(Choice::Inter(mv))
    }

    fn small_block(&mut self, x: usize, y: usize) {
        if self.s.keyframe {
            self.intra_block(x, y, 16);
            return;
        }
        let (mv, cost) = self.search::<16>(x, y);
        // Where the picture before does not help, as with what was hidden.
        let texture = activity(&self.s.source[0], x, y) as f32;
        if cost > texture * 0.7 + 200.0 && cost > self.intra_cost(x, y) {
            self.intra_block(x, y, 16);
        } else {
            self.inter_block(x, y, 16, mv);
        }
    }

    // ------------------------------------------------------------- Motion

    /// Vectors that a decoder knows from around the block: the predictors for
    /// a new vector, and those to take over.
    fn candidates(&self, x: usize, y: usize, size: usize) -> ([Mv; 2], [Mv; 2]) {
        let (l, t, s) = (x as isize, y as isize, size as isize);
        let at = |dx: isize, dy: isize| {
            self.neighbour(x, y, dx, dy).filter(|cell| cell & INTER != 0).map(unpack)
        };
        let (a0, a1) = (at(l - 1, t + s), at(l - 1, t + s - 1));
        let (b0, b1, b2) = (at(l + s, t - 1), at(l + s - 1, t - 1), at(l - 1, t - 1));
        // Prediction (8.5.3.2.6), with one reference picture.
        let above = b0.or(b1).or(b2);
        let left = a0.or(a1).or(above);
        let mut predictors = [[0; 2]; 2];
        let mut count = 0;
        for mv in [left, above.filter(|_| above != left)].into_iter().flatten() {
            predictors[count] = mv;
            count += 1;
        }
        // Merging (8.5.3.2.2), of which two are used.
        let order = [
            a1,
            b1.filter(|_| b1 != a1),
            b0.filter(|_| b0 != b1),
            a0.filter(|_| a0 != a1),
            b2.filter(|_| b2 != a1 && b2 != b1),
        ];
        let mut merge = [[0; 2]; 2];
        for (to, mv) in merge.iter_mut().zip(order.into_iter().flatten()) {
            *to = mv;
        }
        (predictors, merge)
    }

    /// Keeps the block and the samples its filter needs inside of the padding.
    fn clamp(&self, x: usize, y: usize, size: usize, mv: Mv) -> Mv {
        let limit = |v: i16, at: usize, length: usize| {
            let room = PAD as i32 - 8;
            let low = (-(at as i32) - room) * 4;
            let high = (length as i32 - at as i32 - size as i32 + room) * 4;
            // Up to 2048 samples, so that differences fit into 16 bits as well.
            (v as i32).clamp(low.max(-8192), high.min(8191)) as i16
        };
        [limit(mv[0], x, self.s.width), limit(mv[1], y, self.s.height)]
    }

    fn whole_sad<const N: usize>(&self, x: usize, y: usize, mv: Mv) -> u32 {
        let (source, reference) = (&self.s.source[0], &self.s.reference[0]);
        let from = source.at(x as isize, y as isize);
        let to = reference.at(x as isize + (mv[0] >> 2) as isize, y as isize + (mv[1] >> 2) as isize);
        sad::<N>(&source.data[from..], source.stride, &reference.data[to..], reference.stride)
    }

    /// Follows the difference downhill, in whole samples.
    fn search_whole<const N: usize>(&self, x: usize, y: usize, start: Mv) -> (Mv, u32) {
        let start = self.clamp(x, y, N, [start[0] & !3, start[1] & !3]);
        let mut best = (start, self.whole_sad::<N>(x, y, start));
        let good = (N * N) as u32;
        let mut step = if best.1 < good { 4 } else if N == 32 { 32 } else { 8 };
        while step >= 4 {
            for _ in 0..8 {
                let [mx, my] = best.0;
                let before = best;
                for [dx, dy] in [[step, 0], [-step, 0], [0, step], [0, -step]] {
                    let mv = self.clamp(x, y, N, [mx + dx, my + dy]);
                    if mv != [mx, my] {
                        let sad = self.whole_sad::<N>(x, y, mv);
                        if sad < best.1 {
                            best = (mv, sad);
                        }
                    }
                }
                if best.0 == before.0 {
                    break;
                }
            }
            step /= 2;
        }
        best
    }

    /// The best motion for a block, and its cost.
    fn search<const N: usize>(&self, x: usize, y: usize) -> (Mv, f32) {
        let (predictors, merge) = self.candidates(x, y, N);
        let lambda = self.s.lambda;
        let source = &self.s.source[0];
        let from = &source.data[source.at(x as isize, y as isize)..];
        let mut block = [0u8; 1024];
        let mut fine = |mv: Mv| {
            predict_luma(&self.s.reference[0], x, y, N, mv, &mut block);
            sad::<N>(from, source.stride, &block, N) as f32
        };
        let mut best = ([0; 2], f32::MAX);
        for (index, &mv) in merge.iter().enumerate() {
            if self.clamp(x, y, N, mv) != mv || (index == 1 && mv == merge[0]) {
                continue;
            }
            let cost = fine(mv) + lambda * (1 + index) as f32;
            if cost < best.1 {
                best = (mv, cost);
            }
        }
        // Good enough to leave it at that.
        if best.1 < (N * N) as f32 * 0.7 {
            return best;
        }
        let before = unpack(self.s.previous[y / 8 * self.s.info.cells_w + x / 8]);
        let mut starts = [best.0, predictors[0], predictors[1], before, [0; 2]];
        let mut start = (starts[0], u32::MAX);
        for i in 0..starts.len() {
            starts[i] = self.clamp(x, y, N, [starts[i][0] & !3, starts[i][1] & !3]);
            if !starts[..i].contains(&starts[i]) {
                let sad = self.whole_sad::<N>(x, y, starts[i]);
                if sad < start.1 {
                    start = (starts[i], sad);
                }
            }
        }
        let (whole, sad) = self.search_whole::<N>(x, y, start.0);
        let rate = |mv: Mv| {
            let bits = |p: Mv| mvd_bits(mv[0] - p[0]) + mvd_bits(mv[1] - p[1]);
            lambda * (3 + bits(predictors[0]).min(bits(predictors[1]))) as f32
        };
        let mut found = (whole, sad as f32 + rate(whole));
        for step in [2, 1] {
            let [mx, my] = found.0;
            let around = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1], [1, -1], [-1, 1]];
            let mut straight = found;
            for (i, [dx, dy]) in around.into_iter().enumerate() {
                // Diagonals only when a straight step has helped.
                if i == 4 && straight.0 == found.0 {
                    break;
                }
                let mv = self.clamp(x, y, N, [mx + dx * step, my + dy * step]);
                let cost = fine(mv) + rate(mv);
                if cost < straight.1 {
                    straight = (mv, cost);
                }
            }
            found = straight;
        }
        if found.1 < best.1 {
            best = found;
        }
        best
    }

    fn inter_block(&mut self, x: usize, y: usize, size: usize, mv: Mv) {
        let [left, above] = [(1, 0), (0, 1)].map(|(dx, dy)| {
            let cell = self.neighbour(x, y, x as isize - dx, y as isize - dy);
            cell.is_some_and(|cell| cell & SKIPPED != 0) as usize
        });
        let (predictors, merge) = self.candidates(x, y, size);
        let log2 = size.trailing_zeros();
        self.predict_inter(x, y, size, mv);
        let levels = [0, 1, 2].map(|c| {
            let sub = (c > 0) as usize;
            self.residual(c, x >> sub, y >> sub, size >> sub, false)
        });
        let coded = levels.iter().any(|levels| levels.any);
        let index = merge.iter().position(|&known| known == mv);
        let skip = !coded && index.is_some();
        self.cabac.bin(CU_SKIP + left + above, skip);
        let mut cell = INTER | pack(mv) | if size == 32 { LARGE } else { 0 };
        if let (true, Some(index)) = (skip, index) {
            self.cabac.bin(MERGE_IDX, index != 0);
            cell |= SKIPPED;
        } else {
            self.cabac.bin(PRED_MODE, false);
            self.cabac.bin(PART_MODE, true);
            self.cabac.bin(MERGE_FLAG, index.is_some());
            match index {
                Some(index) => self.cabac.bin(MERGE_IDX, index != 0),
                None => {
                    let delta = |p: Mv| [mv[0] - p[0], mv[1] - p[1]];
                    let bits = |d: Mv| mvd_bits(d[0]) + mvd_bits(d[1]);
                    let deltas = predictors.map(delta);
                    let second = bits(deltas[1]) < bits(deltas[0]);
                    self.vector(deltas[second as usize]);
                    self.cabac.bin(MVP_LX, second);
                }
            }
            if index.is_none() {
                self.cabac.bin(RQT_ROOT_CBF, coded);
            }
        }
        self.s.info.set(x, y, size, cell);
        self.s.info.mark(x, y, size, if levels[0].any { CODED } else { 0 });
        if !coded {
            return;
        }
        self.cabac.bin(CBF_CHROMA, levels[1].any);
        self.cabac.bin(CBF_CHROMA, levels[2].any);
        if levels[1].any || levels[2].any {
            self.cabac.bin(CBF_LUMA + 1, levels[0].any);
        }
        for (c, levels) in levels.iter().enumerate() {
            if levels.any {
                let sub = (c > 0) as usize;
                self.coefficients(&levels.data, log2 - sub as u32, c, SCAN_DIAG);
                self.add_residual(c, x >> sub, y >> sub, size >> sub, levels);
            }
        }
    }

    fn vector(&mut self, delta: Mv) {
        let size = delta.map(|v| v.unsigned_abs() as u32);
        self.cabac.bin(ABS_MVD, size[0] > 0);
        self.cabac.bin(ABS_MVD, size[1] > 0);
        for size in size {
            if size > 0 {
                self.cabac.bin(ABS_MVD + 1, size > 1);
            }
        }
        for (size, delta) in size.into_iter().zip(delta) {
            if size > 1 {
                // Exp-Golomb of order one.
                let mut rest = size - 2;
                let mut bits = 1;
                while rest >= 1 << bits {
                    self.cabac.bypass(true);
                    rest -= 1 << bits;
                    bits += 1;
                }
                self.cabac.bypass(false);
                self.cabac.bypass_bits(rest, bits);
            }
            if size > 0 {
                self.cabac.bypass(delta < 0);
            }
        }
    }

    /// Puts the prediction into the picture.
    fn predict_inter(&mut self, x: usize, y: usize, size: usize, mv: Mv) {
        let mut block = [0u8; 1024];
        for c in 0..3 {
            let sub = (c > 0) as usize;
            let (x, y, n) = (x >> sub, y >> sub, size >> sub);
            if c == 0 {
                predict_luma(&self.s.reference[0], x, y, n, mv, &mut block);
            } else {
                predict_chroma(&self.s.reference[c], x, y, n, mv, &mut block);
            }
            let at = self.at(c, x, y);
            let rows = self.part[c][at..].chunks_mut(self.strides[c]);
            for (row, block) in rows.zip(block.chunks_exact(n).take(n)) {
                row[..n].copy_from_slice(block);
            }
        }
    }

    // -------------------------------------------------------------- Intra

    /// The samples around a block (8.4.4.2.2): from the lowest at the left up to
    /// the corner, and on to the right.
    fn around(&self, c: usize, x: usize, y: usize, n: usize) -> [u8; 129] {
        let sub = (c > 0) as usize;
        let mut line = [128u8; 129];
        let mut known = [false; 33];
        // In units of 8 luma samples.
        let unit = 8 >> sub;
        let units = 2 * n / unit;
        let (lx, ly) = (x << sub, y << sub);
        let corner = 2 * n;
        for i in 0..units {
            // From bottom to top.
            let dy = 2 * n - (i + 1) * unit;
            if self.available(lx, ly, lx as isize - 1, (ly + (dy << sub)) as isize) {
                known[i] = true;
                for k in 0..unit {
                    line[i * unit + k] = self.sample(c, x as isize - 1, (y + dy + unit - 1 - k) as isize);
                }
            }
        }
        if self.available(lx, ly, lx as isize - 1, ly as isize - 1) {
            known[units] = true;
            line[corner] = self.sample(c, x as isize - 1, y as isize - 1);
        }
        for i in 0..units {
            let dx = i * unit;
            if self.available(lx, ly, (lx + (dx << sub)) as isize, ly as isize - 1) {
                known[units + 1 + i] = true;
                for k in 0..unit {
                    line[corner + 1 + dx + k] = self.sample(c, (x + dx + k) as isize, y as isize - 1);
                }
            }
        }
        let known = &known[..2 * units + 1];
        let Some(first) = known.iter().position(|&k| k) else { return line };
        let range = |i: usize| match i {
            _ if i < units => i * unit..(i + 1) * unit,
            _ if i == units => corner..corner + 1,
            _ => corner + 1 + (i - units - 1) * unit..corner + 1 + (i - units) * unit,
        };
        // What is missing repeats what comes before it.
        let start = line[range(first).start];
        line[..range(first).start].fill(start);
        for i in first + 1..known.len() {
            if !known[i] {
                let range = range(i);
                let before = line[range.start - 1];
                line[range].fill(before);
            }
        }
        line
    }

    /// A sample that is decoded already, in this row or the last line above it.
    fn sample(&self, c: usize, x: isize, y: isize) -> u8 {
        let top = (self.top >> (c > 0) as usize) as isize;
        if y < top {
            let width = self.s.info.line_w[c];
            return self.s.info.lines[c][(self.row - 1) * width + x as usize].load(Relaxed);
        }
        self.part[c][(y - top) as usize * self.strides[c] + PAD + x as usize]
    }

    #[inline(always)]
    fn at(&self, c: usize, x: usize, y: usize) -> usize {
        (y - (self.top >> (c > 0) as usize)) * self.strides[c] + PAD + x
    }

    /// The best mode for luma, from the samples of the source around it.
    fn choose_mode(&self, x: usize, y: usize, n: usize) -> (u8, u32) {
        let line = self.around(0, x, y, n);
        let filtered = smooth(&line, n);
        let source = &self.s.source[0];
        let from = &source.data[source.at(x as isize, y as isize)..];
        let mut block = [0u8; 1024];
        let mut cost = |mode: u8| {
            let line = if uses_smooth(mode, n) { &filtered } else { &line };
            predict_intra(line, n, mode, true, &mut block);
            let sad = match n {
                8 => sad::<8>(from, source.stride, &block, n),
                16 => sad::<16>(from, source.stride, &block, n),
                _ => sad::<32>(from, source.stride, &block, n),
            };
            // Directions cost more bits than the two smooth modes.
            sad + if mode > 1 { (self.s.lambda * 2.0) as u32 } else { 0 }
        };
        let mut best = (0, cost(0));
        let mut try_mode = |mode: u8, best: &mut (u8, u32)| {
            let cost = cost(mode);
            if cost < best.1 {
                *best = (mode, cost);
            }
        };
        try_mode(1, &mut best);
        if best.1 > (n * n) as u32 / 2 {
            for mode in [2, 6, 10, 14, 18, 22, 26, 30, 34] {
                try_mode(mode, &mut best);
            }
            if best.0 > 1 {
                for step in [2, 1] {
                    let around = best.0;
                    for mode in [around - step, around + step] {
                        if (2..=34).contains(&mode) {
                            try_mode(mode, &mut best);
                        }
                    }
                }
            }
        }
        best
    }

    fn intra_cost(&self, x: usize, y: usize) -> f32 {
        // It takes more to code than motion does.
        self.choose_mode(x, y, 16).1 as f32 * 1.1 + self.s.lambda * 12.0
    }

    fn intra_block(&mut self, x: usize, y: usize, size: usize) {
        if !self.s.keyframe {
            let [left, above] = [(1, 0), (0, 1)].map(|(dx, dy)| {
                let cell = self.neighbour(x, y, x as isize - dx, y as isize - dy);
                cell.is_some_and(|cell| cell & SKIPPED != 0) as usize
            });
            self.cabac.bin(CU_SKIP + left + above, false);
            self.cabac.bin(PRED_MODE, true);
        }
        if size == 16 {
            self.cabac.bin(PART_MODE, true);
        }
        let (mode, cost) = self.choose_mode(x, y, size);
        // The most probable modes (8.4.2).
        let known = |cell: Option<u64>| match cell {
            Some(cell) if cell & INTRA != 0 => (cell >> MODE_SHIFT) as u8 & 63,
            _ => 1,
        };
        let a = known(self.neighbour(x, y, x as isize - 1, y as isize));
        let b = if y == self.top {
            1
        } else {
            known(self.neighbour(x, y, x as isize, y as isize - 1))
        };
        let mut likely = if a == b {
            if a < 2 { [0, 1, 26] } else { [a, 2 + (a + 29) % 32, 2 + (a - 2 + 1) % 32] }
        } else {
            let third = if a != 0 && b != 0 { 0 } else if a != 1 && b != 1 { 1 } else { 26 };
            [a, b, third]
        };
        let index = likely.iter().position(|&m| m == mode);
        self.cabac.bin(PREV_INTRA_LUMA_PRED, index.is_some());
        match index {
            Some(0) => self.cabac.bypass(false),
            Some(index) => self.cabac.bypass_bits(index as u32 + 1, 2),
            None => {
                likely.sort_unstable();
                let rest = likely.iter().rev().fold(mode, |mode, &m| mode - (mode > m) as u8);
                self.cabac.bypass_bits(rest as u32, 5);
            }
        }
        self.cabac.bin(INTRA_CHROMA_PRED, false); // like luma

        let cell = INTRA | (mode as u64) << MODE_SHIFT | if size == 32 { LARGE } else { 0 };
        self.s.info.set(x, y, size, cell);
        // Smaller transforms follow edges, whose prediction is then closer.
        let split = cost > (size * size) as u32 * 5 / 2;
        let log2 = size.trailing_zeros();
        self.cabac.bin(SPLIT_TRANSFORM + 5 - log2 as usize, split);
        if !split {
            self.intra_unit(x, y, size, mode, 0);
            return;
        }
        // Whether any part has chroma is only known after coding them, so it
        // is said that they do, and each part tells for itself.
        self.cabac.bin(CBF_CHROMA, true);
        self.cabac.bin(CBF_CHROMA, true);
        for i in 0..4 {
            self.intra_unit(x + i % 2 * size / 2, y + i / 2 * size / 2, size / 2, mode, 1);
        }
    }

    /// Predicts and codes a transform block.
    fn intra_unit(&mut self, x: usize, y: usize, size: usize, mode: u8, depth: usize) {
        let levels = [0, 1, 2].map(|c| {
            let sub = (c > 0) as usize;
            let (x, y, n) = (x >> sub, y >> sub, size >> sub);
            let mut line = self.around(c, x, y, n);
            if c == 0 && uses_smooth(mode, n) {
                line = smooth(&line, n);
            }
            let mut block = [0u8; 1024];
            predict_intra(&line, n, mode, c == 0, &mut block);
            let at = self.at(c, x, y);
            for (row, block) in self.part[c][at..].chunks_mut(self.strides[c]).zip(block.chunks_exact(n).take(n)) {
                row[..n].copy_from_slice(block);
            }
            let levels = self.residual(c, x, y, n, true);
            if levels.any {
                self.add_residual(c, x, y, n, &levels);
            }
            levels
        });
        self.cabac.bin(CBF_CHROMA + depth, levels[1].any);
        self.cabac.bin(CBF_CHROMA + depth, levels[2].any);
        self.cabac.bin(CBF_LUMA + (depth == 0) as usize, levels[0].any);
        self.s.info.mark(x, y, size, if levels[0].any { CODED } else { 0 });
        for (c, levels) in levels.iter().enumerate() {
            if levels.any {
                let n = size >> (c > 0) as usize;
                let scan = match mode {
                    6..=14 if n == 4 || (n == 8 && c == 0) => SCAN_VERT,
                    22..=30 if n == 4 || (n == 8 && c == 0) => SCAN_HORIZ,
                    _ => SCAN_DIAG,
                };
                self.coefficients(&levels.data, n.trailing_zeros(), c, scan);
            }
        }
    }

    // ----------------------------------------------------------- Residual

    /// Transforms and quantises what the prediction in the picture lacks.
    fn residual(&self, c: usize, x: usize, y: usize, n: usize, intra: bool) -> Levels {
        let source = &self.s.source[c];
        let from = source.data[source.at(x as isize, y as isize)..].chunks(source.stride);
        let made = self.part[c][self.at(c, x, y)..].chunks(self.strides[c]);
        let mut block = [0i32; 1024];
        let mut sum = 0u32;
        for ((row, from), made) in block.chunks_exact_mut(n).take(n).zip(from).zip(made) {
            for ((to, &a), &b) in row.iter_mut().zip(from).zip(made) {
                *to = a as i32 - b as i32;
                sum += to.unsigned_abs();
            }
        }
        let qp = if c == 0 { self.s.qp } else { self.s.qp_c };
        let mut levels = Levels { data: [0; 1024], any: false };
        const SCALES: [i32; 6] = [26214, 23302, 20560, 18396, 16384, 14564];
        let log2 = n.trailing_zeros() as i32;
        let shift = 14 + qp / 6 + 15 - 8 - log2;
        let scale = SCALES[qp as usize % 6];
        let rounding = if intra { 171 } else { 85 } << (shift - 9);
        // No coefficient can be larger than the sum allows: the factors of the
        // transform are at most 90, and the two passes divide by 2^(2 log2 + 5).
        let largest = (sum as i64 * 90 * 90) >> (2 * log2 + 5);
        if largest * (scale as i64) + (rounding as i64) < 1 << shift {
            return levels;
        }
        match n {
            // Only for chroma: 4x4 luma would take the sine transform.
            4 => forward::<4>(&mut block),
            8 => forward::<8>(&mut block),
            16 => forward::<16>(&mut block),
            _ => forward::<32>(&mut block),
        }
        let mut any = 0;
        for (to, &v) in levels.data[..n * n].iter_mut().zip(&block) {
            // Within 32 bits: a coefficient has 16, and the scale 15.
            let size = ((v.unsigned_abs() * scale as u32 + rounding as u32) >> shift) as i32;
            *to = if v < 0 { -size } else { size } as i16;
            any |= size;
        }
        levels.any = any != 0;
        levels
    }

    /// Adds what a decoder gets from the levels to the picture.
    fn add_residual(&mut self, c: usize, x: usize, y: usize, n: usize, levels: &Levels) {
        let qp = if c == 0 { self.s.qp } else { self.s.qp_c };
        let log2 = n.trailing_zeros();
        let (mut columns, mut rows) = (0, 0);
        for (y, row) in levels.data[..n * n].chunks_exact(n).enumerate() {
            for (x, &level) in row.iter().enumerate() {
                if level != 0 {
                    self.levels[y * n + x] = dequantize(level as i32, qp, 8, log2, 16) as i16;
                    columns = columns.max(x + 1);
                    rows = y + 1;
                }
            }
        }
        let at = self.at(c, x, y);
        let block = Coefficients { levels: &mut self.levels, n, columns, rows };
        add_to_picture(block, Kind::Dct, 8, &mut self.part[c][at..], self.strides[c]);
    }

    /// `residual_coding` (7.3.8.11) of a block that has at least one level.
    fn coefficients(&mut self, levels: &[i16; 1024], log2: u32, c: usize, scan: u8) {
        let n = 1usize << log2;
        let order = scan_order(log2, scan);
        let chroma = c > 0;
        let cabac = &mut self.cabac;
        // Groups of 4x4, by their place in the order, and the last level.
        let groups = n * n / 16;
        let group_has = |i: usize| {
            let (x, y) = order[i * 16];
            (0..4).any(|r| levels[(y as usize + r) * n + x as usize..][..4] != [0; 4])
        };
        let last_group = (0..groups).rev().find(|&i| group_has(i)).unwrap_or(0);
        let level_at = |at: usize| levels[order[at].1 as usize * n + order[at].0 as usize];
        let last = (0..16).rev().find(|&i| level_at(last_group * 16 + i) != 0).unwrap_or(0);

        let (mut lx, mut ly) = order[last_group * 16 + last];
        if scan == SCAN_VERT {
            std::mem::swap(&mut lx, &mut ly);
        }
        let mut suffixes = [(0, 0); 2];
        for (axis, at) in [lx as u32, ly as u32].into_iter().enumerate() {
            let (prefix, suffix, bits) = if at < 4 {
                (at, 0, 0)
            } else {
                let bits = 30 - at.leading_zeros();
                (2 * bits + 2 + (at >> bits & 1), at & ((1 << bits) - 1), bits)
            };
            for i in 0..prefix {
                cabac.bin(last_sig_ctx(c, log2, i) + axis * 18, true);
            }
            if prefix < 2 * log2 - 1 {
                cabac.bin(last_sig_ctx(c, log2, prefix) + axis * 18, false);
            }
            suffixes[axis] = (suffix, bits);
        }
        for (suffix, bits) in suffixes {
            cabac.bypass_bits(suffix, bits);
        }

        let mut coded = [[false; 9]; 9];
        let mut greater1 = 1;
        for i in (0..=last_group).rev() {
            let (gx, gy) = (order[i * 16].0 as usize / 4, order[i * 16].1 as usize / 4);
            let (right, below) = (coded[gy][gx + 1], coded[gy + 1][gx]);
            let mut implied = false;
            let mut has = true;
            if i > 0 && i < last_group {
                has = group_has(i);
                cabac.bin(CODED_SUB_BLOCK + (right || below) as usize + 2 * chroma as usize, has);
                implied = has;
            }
            coded[gy][gx] = has;
            if !has {
                continue;
            }
            let (row, offset) = match (log2, chroma) {
                (2, _) => (0, 27 * chroma as usize),
                (_, false) => (
                    1 + right as usize + 2 * below as usize,
                    3 * (gx > 0 || gy > 0) as usize
                        + if log2 > 3 { 21 } else if scan == SCAN_DIAG { 9 } else { 15 },
                ),
                (_, true) => (1 + right as usize + 2 * below as usize, 27 + if log2 == 3 { 9 } else { 12 }),
            };
            // Levels that are not zero, from the last to the first.
            let mut found = [0i16; 16];
            let mut count = 0;
            let mut position = 15;
            if i == last_group {
                found[0] = level_at(i * 16 + last);
                count = 1;
                position = last as i32 - 1;
            }
            let map = &CTX_IDX_MAP[scan as usize][row * 16..];
            while position >= 0 {
                let level = level_at(i * 16 + position as usize);
                if position > 0 || !(implied && count == 0) {
                    let ctx = if position > 0 {
                        map[position as usize] as usize + offset
                    } else if i == 0 {
                        27 * chroma as usize
                    } else {
                        2 + offset
                    };
                    cabac.bin(SIG_COEFF + ctx, level != 0);
                }
                if level != 0 {
                    found[count] = level;
                    count += 1;
                }
                position -= 1;
            }
            if count == 0 {
                continue;
            }
            let mut set = if i > 0 && !chroma { 2 } else { 0 };
            if i != last_group && greater1 == 0 {
                set += 1;
            }
            greater1 = 1;
            let mut first = None;
            for (k, level) in found[..count.min(8)].iter().enumerate() {
                let large = level.unsigned_abs() > 1;
                cabac.bin(GT1 + 16 * chroma as usize + 4 * set + greater1, large);
                if large {
                    greater1 = 0;
                    first = first.or(Some(k));
                } else if greater1 > 0 && greater1 < 3 {
                    greater1 += 1;
                }
            }
            if let Some(k) = first {
                cabac.bin(GT2 + 4 * chroma as usize + set, found[k].unsigned_abs() > 2);
            }
            let signs = found[..count].iter().fold(0, |signs, &level| signs << 1 | (level < 0) as u32);
            cabac.bypass_bits(signs, count as u32);
            let mut rice = 0;
            for (k, level) in found[..count].iter().enumerate() {
                let size = level.unsigned_abs() as u32;
                let base = match first {
                    _ if k >= 8 => 1,
                    Some(first) if k == first => 3,
                    _ => 2,
                };
                if size >= base {
                    remaining(cabac, size - base, rice);
                    if size > 3 << rice {
                        rice = (rice + 1).min(4);
                    }
                }
            }
        }
    }
}

enum Choice {
    Inter(Mv),
    Intra,
}

/// `coeff_abs_level_remaining` (9.3.3.11).
fn remaining(cabac: &mut Cabac, value: u32, rice: u32) {
    if value < 3 << rice {
        let ones = value >> rice;
        cabac.bypass_bits((1 << (ones + 1)) - 2, ones + 1);
        cabac.bypass_bits(value & ((1 << rice) - 1), rice);
        return;
    }
    let mut bits = rice;
    let mut rest = value - (3 << rice);
    while rest >= 1 << bits {
        rest -= 1 << bits;
        bits += 1;
    }
    let ones = 3 + bits - rice;
    for _ in 0..ones {
        cabac.bypass(true);
    }
    cabac.bypass(false);
    cabac.bypass_bits(rest >> (bits / 2), bits - bits / 2);
    cabac.bypass_bits(rest & ((1 << (bits / 2)) - 1), bits / 2);
}

fn mvd_bits(delta: i16) -> u32 {
    match delta.unsigned_abs() {
        0 => 1,
        1 => 3,
        size => 2 * (15 - size.leading_zeros()) + 4,
    }
}

/// How far 16x16 samples are from their mean, in sum.
fn activity(plane: &Plane, x: usize, y: usize) -> u32 {
    let at = plane.at(x as isize, y as isize);
    let rows = || plane.data[at..].chunks(plane.stride).take(16);
    let sum: u32 = rows().map(|row| row[..16].iter().map(|&v| v as u32).sum::<u32>()).sum();
    let mean = ((sum + 128) >> 8) as u8;
    rows().map(|row| row[..16].iter().map(|&v| v.abs_diff(mean) as u32).sum::<u32>()).sum()
}

#[inline]
fn sad<const N: usize>(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> u32 {
    let mut sum = 0;
    for y in 0..N {
        let a: &[u8; N] = a[y * a_stride..][..N].try_into().unwrap();
        let b: &[u8; N] = b[y * b_stride..][..N].try_into().unwrap();
        // A row of 32 differences fits into 16 bits.
        let mut row = 0u16;
        for x in 0..N {
            row += a[x].abs_diff(b[x]) as u16;
        }
        sum += row as u32;
    }
    sum
}

const LUMA_FILTER: [[i16; 8]; 4] = [
    [0, 0, 0, 64, 0, 0, 0, 0],
    [-1, 4, -10, 58, 17, -5, 1, 0],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [0, 1, -5, 17, 58, -10, 4, -1],
];

const CHROMA_FILTER: [[i16; 4]; 8] = [
    [0, 64, 0, 0],
    [-2, 58, 10, -2],
    [-4, 54, 16, -2],
    [-6, 46, 28, -4],
    [-4, 36, 36, -4],
    [-4, 28, 46, -6],
    [-2, 16, 54, -4],
    [-2, 10, 58, -2],
];

fn predict_luma(reference: &Plane, x: usize, y: usize, n: usize, mv: Mv, out: &mut [u8; 1024]) {
    let at = reference.at(x as isize + (mv[0] >> 2) as isize, y as isize + (mv[1] >> 2) as isize);
    let filters = [LUMA_FILTER[mv[0] as usize & 3], LUMA_FILTER[mv[1] as usize & 3]];
    interpolate::<8>(reference, at, n, [mv[0] & 3 != 0, mv[1] & 3 != 0], filters, out);
}

fn predict_chroma(reference: &Plane, x: usize, y: usize, n: usize, mv: Mv, out: &mut [u8; 1024]) {
    let at = reference.at(x as isize + (mv[0] >> 3) as isize, y as isize + (mv[1] >> 3) as isize);
    let filters = [CHROMA_FILTER[mv[0] as usize & 7], CHROMA_FILTER[mv[1] as usize & 7]];
    interpolate::<4>(reference, at, n, [mv[0] & 7 != 0, mv[1] & 7 != 0], filters, out);
}

/// Fractional samples (8.5.3.3.3), rounded to 8 bits as for one reference.
fn interpolate<const T: usize>(
    reference: &Plane,
    at: usize,
    n: usize,
    fraction: [bool; 2],
    [across, down]: [[i16; T]; 2],
    out: &mut [u8; 1024],
) {
    let (data, stride) = (&reference.data[..], reference.stride);
    let before = T / 2 - 1;
    match fraction {
        [false, false] => {
            for y in 0..n {
                out[y * n..][..n].copy_from_slice(&data[at + y * stride..][..n]);
            }
        }
        [true, false] => {
            for y in 0..n {
                let from = &data[at + y * stride - before..][..n + T];
                for (x, to) in out[y * n..][..n].iter_mut().enumerate() {
                    let sum: i16 = (0..T).map(|k| from[x + k] as i16 * across[k]).sum();
                    *to = ((sum + 32) >> 6).clamp(0, 255) as u8;
                }
            }
        }
        [false, true] => {
            for y in 0..n {
                let rows: [&[u8]; T] = std::array::from_fn(|k| &data[at + (y + k) * stride - before * stride..][..n]);
                for (x, to) in out[y * n..][..n].iter_mut().enumerate() {
                    let sum: i16 = (0..T).map(|k| rows[k][x] as i16 * down[k]).sum();
                    *to = ((sum + 32) >> 6).clamp(0, 255) as u8;
                }
            }
        }
        [true, true] => {
            let mut middle = [0i16; 32 * (32 + 8)];
            for y in 0..n + T - 1 {
                let from = &data[at + y * stride - before * stride - before..][..n + T];
                for (x, to) in middle[y * n..][..n].iter_mut().enumerate() {
                    *to = (0..T).map(|k| from[x + k] as i16 * across[k]).sum();
                }
            }
            for y in 0..n {
                let rows: [&[i16]; T] = std::array::from_fn(|k| &middle[(y + k) * n..][..n]);
                for (x, to) in out[y * n..][..n].iter_mut().enumerate() {
                    let sum: i32 = (0..T).map(|k| rows[k][x] as i32 * down[k] as i32).sum();
                    // To 14 bits first, and then to eight.
                    *to = (((sum >> 6) + 32) >> 6).clamp(0, 255) as u8;
                }
            }
        }
    }
}

/// Whether the neighbours are smoothed for a luma block (8.4.4.2.3).
fn uses_smooth(mode: u8, n: usize) -> bool {
    if mode == 1 || n == 4 {
        return false;
    }
    let distance = if mode == 0 { 8 } else { mode.abs_diff(26).min(mode.abs_diff(10)) };
    distance > match n { 8 => 7, 16 => 1, _ => 0 }
}

fn smooth(line: &[u8; 129], n: usize) -> [u8; 129] {
    let mut out = *line;
    for i in 1..4 * n {
        out[i] = ((line[i - 1] as u16 + 2 * line[i] as u16 + line[i + 1] as u16 + 2) >> 2) as u8;
    }
    out
}

/// `line` goes from the lower left over the corner, at `2 * n`, to the upper
/// right (8.4.4.2.4 to 8.4.4.2.6).
fn predict_intra(line: &[u8; 129], n: usize, mode: u8, luma: bool, out: &mut [u8; 1024]) {
    let corner = 2 * n;
    let top = &line[corner + 1..];
    let left = |y: usize| line[corner - 1 - y];
    let log2 = n.trailing_zeros();
    match mode {
        0 => {
            let (right, bottom) = (top[n] as i32, left(n) as i32);
            for y in 0..n {
                let start = left(y) as i32;
                for x in 0..n {
                    let across = (n - 1 - x) as i32 * start + (x + 1) as i32 * right;
                    let down = (n - 1 - y) as i32 * top[x] as i32 + (y + 1) as i32 * bottom;
                    out[y * n + x] = ((across + down + n as i32) >> (log2 + 1)) as u8;
                }
            }
        }
        1 => {
            let sum: u32 = (0..n).map(|i| top[i] as u32 + left(i) as u32).sum();
            let mean = (sum + n as u32) >> (log2 + 1);
            out[..n * n].fill(mean as u8);
            if luma && n < 32 {
                for i in 1..n {
                    out[i] = ((top[i] as u32 + 3 * mean + 2) >> 2) as u8;
                    out[i * n] = ((left(i) as u32 + 3 * mean + 2) >> 2) as u8;
                }
                out[0] = ((left(0) as u32 + 2 * mean + top[0] as u32 + 2) >> 2) as u8;
            }
        }
        _ => {
            const ANGLES: [i32; 33] = [
                32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32, -26, -21, -17, -13, -9,
                -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32,
            ];
            let angle = ANGLES[mode as usize - 2];
            let vertical = mode >= 18;
            // The side that the direction starts from; the other one only counts
            // for negative angles.
            let main = |i: usize| if vertical { line[corner + i] } else { line[corner - i] };
            let side = |i: usize| if vertical { line[corner - i] } else { line[corner + i] };
            let mut reference = [0u8; 97];
            let zero = 32;
            for i in 0..=if angle < 0 { n } else { 2 * n } {
                reference[zero + i] = main(i);
            }
            let last = (n as i32 * angle) >> 5;
            if last < -1 {
                let inverse = (8192.0 / angle as f64).round() as i32;
                for i in last..0 {
                    reference[(zero as i32 + i) as usize] = side(((i * inverse + 128) >> 8) as usize);
                }
            }
            for i in 0..n {
                let position = (i as i32 + 1) * angle;
                let (whole, part) = (position >> 5, position & 31);
                let from = &reference[(zero as i32 + 1 + whole) as usize..];
                for k in 0..n {
                    let v = if part == 0 {
                        from[k]
                    } else {
                        (((32 - part) * from[k] as i32 + part * from[k + 1] as i32 + 16) >> 5) as u8
                    };
                    out[if vertical { i * n + k } else { k * n + i }] = v;
                }
            }
            if angle == 0 && luma && n < 32 {
                let start = main(1) as i32;
                for i in 0..n {
                    let v = (start + ((side(i + 1) as i32 - line[corner] as i32) >> 1)).clamp(0, 255) as u8;
                    out[if vertical { i * n } else { i }] = v;
                }
            }
        }
    }
}

/// The forward transform, scaled as the inverse one expects it.
fn forward<const N: usize>(block: &mut [i32; 1024]) {
    let log2 = N.trailing_zeros();
    let mut half = [[0i32; N]; N];
    let factor = |k: usize, i: usize| oc_hevc::dct_table::DCT32[k * (32 / N)][i] as i32;
    let table: [[i32; N]; N] = std::array::from_fn(|k| std::array::from_fn(|i| factor(k, i)));
    let mut rows: [[i32; N]; N] = std::array::from_fn(|y| block[y * N..][..N].try_into().unwrap());
    // Columns first: every pass works on whole rows, and writes the result
    // turned, so that the second one is the same.
    for shift in [log2 - 1, log2 + 6] {
        for k in 0..N {
            // Even and odd frequencies see the sums and differences of the two
            // halves.
            let mut line = [0i32; N];
            for i in 0..N / 2 {
                let f = table[k][i];
                let (a, b) = (&rows[i], &rows[N - 1 - i]);
                if k % 2 == 0 {
                    for x in 0..N {
                        line[x] += f * (a[x] + b[x]);
                    }
                } else {
                    for x in 0..N {
                        line[x] += f * (a[x] - b[x]);
                    }
                }
            }
            let rounding = 1 << shift >> 1;
            for x in 0..N {
                half[x][k] = (line[x] + rounding) >> shift;
            }
        }
        rows = half;
    }
    for (row, from) in block.chunks_exact_mut(N).zip(&rows) {
        row.copy_from_slice(from);
    }
}

// ----------------------------------------------------------------- Deblocking

const TC: [u8; 54] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
    4, 4, 4, 5, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 22, 24,
];

fn beta(qp: i32) -> i32 {
    match qp {
        ..=15 => 0,
        16..=28 => qp - 10,
        _ => 2 * qp - 38,
    }
}

/// Filters the edges of a plane (8.7.2): first all vertical ones, and then the
/// horizontal ones.
fn deblock(plane: &mut Plane, c: usize, info: &Info, qp: i32, threads: usize) {
    let sub = (c > 0) as usize;
    let (stride, height) = (plane.stride, plane.height);
    // Edges are 8 luma or 8 chroma samples apart, and parts of an edge 8 luma
    // samples long, as nothing here is smaller.
    let step = 8 << sub;
    let part = 8 >> sub;
    let (width_l, height_l) = (plane.width << sub, height << sub);
    let edge = |x: usize, y: usize, vertical: bool| -> i32 {
        let here = info.cell(x, y);
        if here & if vertical { LEFT_EDGE } else { TOP_EDGE } == 0 {
            return 0;
        }
        let there = if vertical { info.cell(x - 1, y) } else { info.cell(x, y - 1) };
        if (here | there) & INTRA != 0 {
            return 2;
        }
        let (a, b) = (unpack(here), unpack(there));
        let apart = (0..2).any(|i| (a[i] as i32 - b[i] as i32).abs() >= 4);
        (c == 0 && ((here | there) & CODED != 0 || apart)) as i32
    };
    let run = |chunks: Vec<(usize, &mut [u8])>, vertical: bool| {
        let queue = Mutex::new(chunks.into_iter());
        let work = || loop {
            let Some((index, data)) = queue.lock().unwrap().next() else { break };
            let filter = |data: &mut [u8], at: usize, strength: i32| {
                let (across, along) = if vertical { (1, stride) } else { (stride, 1) };
                if c == 0 {
                    for half in 0..2 {
                        filter_luma(data, at + half * 4 * along, across, along, qp, strength);
                    }
                } else {
                    filter_chroma(data, at, across, along, part, qp);
                }
            };
            if vertical {
                let top = index * CTB;
                for y in (top..(top + CTB).min(height_l)).step_by(8) {
                    for x in (step..width_l).step_by(step) {
                        let strength = edge(x, y, true);
                        if strength > sub as i32 {
                            filter(data, ((y - top) >> sub) * stride + PAD + (x >> sub), strength);
                        }
                    }
                }
            } else {
                // These start 4 lines above the first edge.
                let top = index * CTB;
                for y in (top..(top + CTB).min(height_l)).step_by(step).filter(|&y| y > 0) {
                    for x in (0..width_l).step_by(8) {
                        let strength = edge(x, y, false);
                        if strength > sub as i32 {
                            filter(data, (((y - top) >> sub) + 4) * stride + PAD + (x >> sub), strength);
                        }
                    }
                }
            }
        };
        std::thread::scope(|scope| {
            for _ in 1..threads {
                scope.spawn(work);
            }
            work();
        });
    };
    let size = (CTB >> sub) * stride;
    let first = PAD * stride;
    let end = (PAD + height) * stride;
    run(plane.data[first..end].chunks_mut(size).enumerate().collect(), true);
    run(plane.data[first - 4 * stride..end].chunks_mut(size).enumerate().collect(), false);
}

/// Four lines across a luma edge.
fn filter_luma(data: &mut [u8], at: usize, across: usize, along: usize, qp: i32, strength: i32) {
    let tc = TC[(qp + 2 * (strength - 1)).clamp(0, 53) as usize] as i32;
    let beta = beta(qp.clamp(0, 51));
    let p = |data: &[u8], line: usize, i: usize| data[at + line * along - (i + 1) * across] as i32;
    let q = |data: &[u8], line: usize, i: usize| data[at + line * along + i * across] as i32;
    let bend = |line: usize| {
        (
            (p(data, line, 2) - 2 * p(data, line, 1) + p(data, line, 0)).abs(),
            (q(data, line, 2) - 2 * q(data, line, 1) + q(data, line, 0)).abs(),
        )
    };
    let ((p0, q0), (p3, q3)) = (bend(0), bend(3));
    if p0 + q0 + p3 + q3 >= beta {
        return;
    }
    let flat = |line: usize, bend: i32| {
        2 * bend < beta >> 2
            && (p(data, line, 3) - p(data, line, 0)).abs() + (q(data, line, 0) - q(data, line, 3)).abs() < beta >> 3
            && (p(data, line, 0) - q(data, line, 0)).abs() < (5 * tc + 1) >> 1
    };
    let strong = flat(0, p0 + q0) && flat(3, p3 + q3);
    let side = (beta + (beta >> 1)) >> 3;
    let (more_p, more_q) = (p0 + p3 < side, q0 + q3 < side);
    for line in 0..4 {
        let ps: [i32; 4] = std::array::from_fn(|i| p(data, line, i));
        let qs: [i32; 4] = std::array::from_fn(|i| q(data, line, i));
        let start = at + line * along;
        if strong {
            let near = |v: i32, old: i32| v.clamp(old - 2 * tc, old + 2 * tc) as u8;
            for (own, other, sign) in [(ps, qs, -1isize), (qs, ps, 1)] {
                let new = [
                    (own[2] + 2 * own[1] + 2 * own[0] + 2 * other[0] + other[1] + 4) >> 3,
                    (own[2] + own[1] + own[0] + other[0] + 2) >> 2,
                    (2 * own[3] + 3 * own[2] + own[1] + own[0] + other[0] + 4) >> 3,
                ];
                for (i, v) in new.into_iter().enumerate() {
                    let i_at = if sign < 0 { start - (i + 1) * across } else { start + i * across };
                    data[i_at] = near(v, own[i]);
                }
            }
            continue;
        }
        let delta = (9 * (qs[0] - ps[0]) - 3 * (qs[1] - ps[1]) + 8) >> 4;
        if delta.abs() >= tc * 10 {
            continue;
        }
        let delta = delta.clamp(-tc, tc);
        data[start - across] = (ps[0] + delta).clamp(0, 255) as u8;
        data[start] = (qs[0] - delta).clamp(0, 255) as u8;
        let half = tc >> 1;
        if more_p {
            let d = ((((ps[2] + ps[0] + 1) >> 1) - ps[1] + delta) >> 1).clamp(-half, half);
            data[start - 2 * across] = (ps[1] + d).clamp(0, 255) as u8;
        }
        if more_q {
            let d = ((((qs[2] + qs[0] + 1) >> 1) - qs[1] - delta) >> 1).clamp(-half, half);
            data[start + across] = (qs[1] + d).clamp(0, 255) as u8;
        }
    }
}

fn filter_chroma(data: &mut [u8], at: usize, across: usize, along: usize, lines: usize, qp_c: i32) {
    let tc = TC[(qp_c + 2).clamp(0, 53) as usize] as i32;
    for line in 0..lines {
        let start = at + line * along;
        let v = |i: isize| data[(start as isize + i * across as isize) as usize] as i32;
        let delta = ((((v(0) - v(-1)) << 2) + v(-2) - v(1) + 4) >> 3).clamp(-tc, tc);
        let (p, q) = (v(-1) + delta, v(0) - delta);
        data[start - across] = p.clamp(0, 255) as u8;
        data[start] = q.clamp(0, 255) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A textured picture that moves, with a part that moves differently and
    /// some noise.
    fn picture(w: usize, h: usize, t: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(w * h * 3 / 2);
        let value = |x: f64, y: f64| 120.0 + 60.0 * (x / 9.0).sin() * (y / 13.0).cos() + 30.0 * ((x + 2.0 * y) / 31.0).sin();
        let mut noise = 1u32 + t as u32;
        for y in 0..h {
            for x in 0..w {
                noise = noise.wrapping_mul(1664525).wrapping_add(1013904223);
                let inside = (x / 40 + y / 40) % 5 == 0;
                let shift = if inside { -2.25 } else { 1.5 } * t as f64;
                let detail = value(x as f64 + shift, y as f64 + 0.75 * t as f64) + (noise >> 30) as f64;
                // Flat and slanted areas next to detailed ones, so that blocks of
                // all sizes and directions meet.
                let slope = [0.3, 0.8, -0.6][(x / 64 + y / 32) % 3];
                let flat = 90.0 + 0.2 * (x as f64 * slope + y as f64 + t as f64);
                out.push(if (x / 48 + y / 32 * 3) % 4 < 2 { detail } else { flat } as u8);
            }
        }
        for c in 0..2 {
            for y in 0..h / 2 {
                for x in 0..w / 2 {
                    out.push((128.0 + 40.0 * ((x + c * 9 + t) as f64 / 17.0).sin() + (y % 30) as f64) as u8);
                }
            }
        }
        out
    }

    fn round_trip(w: usize, h: usize, qp: i32, frames: usize, threads: usize) -> (usize, f64) {
        let config = VideoConfig {
            width: w,
            height: h,
            qp,
            keyframe_interval: 5,
            fps: 30.0,
            color: Some([1, 1, 1]),
            threads,
        };
        let mut encoder = VideoEncoder::new(config).unwrap();
        let mut stream = Vec::new();
        let mut add = |nal: &[u8]| {
            stream.extend_from_slice(&[0, 0, 0, 1]);
            stream.extend_from_slice(nal);
        };
        encoder.parameter_sets().iter().for_each(|nal| add(nal));
        let mut made = Vec::new();
        let mut error = 0.0;
        for t in 0..frames {
            let source = picture(w, h, t);
            if t == 3 {
                encoder.set_qp(qp + 6);
            }
            let frame = encoder.encode(&source).unwrap();
            assert_eq!(frame.keyframe, t % 5 == 0);
            add(&frame.nal);
            let picture = encoder.reconstruction();
            error += source.iter().zip(&picture).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum::<f64>();
            made.push(picture);
        }
        let size = stream.len();
        let pictures = oc_hevc::Decoder::new().decode_annex_b(&stream).unwrap();
        assert_eq!(pictures.len(), frames);
        for (t, (picture, made)) in pictures.iter().zip(&made).enumerate() {
            assert_eq!((picture.visible_width, picture.visible_height), (w, h));
            let mut decoded = Vec::new();
            for (plane, (w, h)) in [(&picture.y, (w, h)), (&picture.u, (w / 2, h / 2)), (&picture.v, (w / 2, h / 2))] {
                for y in 0..h {
                    decoded.extend(plane.data[y * plane.width..][..w].iter().map(|&v| v as u8));
                }
            }
            let wrong = decoded.iter().zip(made).position(|(a, b)| a != b);
            assert_eq!(wrong.map(|at| (at % w, at / w)), None, "{w}x{h} qp {qp} picture {t}");
        }
        let mse = error / (w * h * 3 / 2 * frames) as f64;
        (size, 10.0 * (255.0f64 * 255.0 / mse).log10())
    }

    #[test]
    fn a_decoder_gets_what_the_encoder_has() {
        for (w, h) in [(64, 64), (16, 16), (18, 34), (32, 96), (200, 120), (322, 178)] {
            for qp in [4, 22, 30, 44] {
                round_trip(w, h, qp, 7, 3);
            }
        }
    }

    #[test]
    fn predictions_are_those_of_the_decoder() {
        let mut state = 9u32;
        for n in [8usize, 16, 32] {
            for mode in 0..=34 {
                // The block in the middle of 3x3, with everything around it known.
                let mut picture = oc_hevc::picture::Picture::new(128, 128, 8, 1);
                for v in &mut picture.y.data {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    *v = (state >> 24) as u16;
                }
                let (x, y) = (32, 32);
                // Only what comes before the block is decoded.
                picture.info.set_pred(0, 0, 128, 32, oc_hevc::picture::PRED_INTRA, 5);
                picture.info.set_pred(0, 32, 32, 32, oc_hevc::picture::PRED_INTRA, 5);
                let mut line = [0u8; 129];
                let sample = |x: usize, y: usize| picture.y.data[y * 128 + x] as u8;
                for i in 0..2 * n {
                    // Below this row of blocks nothing is there yet.
                    line[2 * n - 1 - i] = sample(x - 1, (y + i).min(63));
                    line[2 * n + 1 + i] = sample(x + i, y - 1);
                }
                line[2 * n] = sample(x - 1, y - 1);
                let line = if uses_smooth(mode, n) { smooth(&line, n) } else { line };
                let mut block = [0u8; 1024];
                predict_intra(&line, n, mode, true, &mut block);
                oc_hevc::intra::predict(&mut picture, 0, x, y, n, mode, false, false, 5, 2);
                for i in 0..n * n {
                    let expected = picture.y.data[(y + i / n) * 128 + x + i % n];
                    assert_eq!(block[i] as u16, expected, "size {n} mode {mode} at {},{}", i % n, i / n);
                }
            }
        }
    }

    #[test]
    fn residuals_and_levels_survive_noise() {
        // Every mode and size of transform, with levels of any size.
        let (w, h) = (256, 128);
        let mut state = 5u32;
        let mut encoder = VideoEncoder::new(VideoConfig {
            width: w, height: h, qp: 1, keyframe_interval: 3, fps: 30.0, color: None, threads: 0,
        })
        .unwrap();
        let mut decoder = oc_hevc::Decoder::new();
        let mut stream = Vec::new();
        let mut made = Vec::new();
        for nal in encoder.parameter_sets() {
            stream.extend([0, 0, 0, 1]);
            stream.extend(nal);
        }
        for t in 0..12 {
            // Diagonal lines of every direction, and noise that grows.
            let yuv: Vec<u8> = (0..w * h * 3 / 2)
                .map(|i| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    let (x, y) = (i % w, i / w);
                    let slope = (x / 32 + y / 32 * 8) as i32 - 16;
                    let line = (x as i32 * 8 + y as i32 * slope) / 40 % 2 * 160;
                    (40 + line + (state % (1 + t * 20)) as i32).clamp(0, 255) as u8
                })
                .collect();
            stream.extend([0, 0, 0, 1]);
            stream.extend(encoder.encode(&yuv).unwrap().nal);
            made.push(encoder.reconstruction());
        }
        for (t, (picture, made)) in decoder.decode_annex_b(&stream).unwrap().iter().zip(&made).enumerate() {
            let luma: Vec<u8> = picture.y.data.iter().map(|&v| v as u8).collect();
            let wrong = luma.iter().zip(made).position(|(a, b)| a != b);
            assert_eq!(wrong.map(|at| (at % w, at / w)), None, "picture {t}");
        }
    }

    #[test]
    fn threads_do_not_change_the_result() {
        assert_eq!(round_trip(322, 178, 27, 6, 1), round_trip(322, 178, 27, 6, 8));
    }

    #[test]
    fn quality_follows_the_quantiser() {
        let (large, good) = round_trip(320, 176, 20, 6, 0);
        let (small, poor) = round_trip(320, 176, 34, 6, 0);
        assert!(good > 40.0 && poor > 31.0 && good > poor + 5.0, "{good} {poor}");
        assert!(small * 5 < large * 2, "{small} {large}");
    }

    #[test]
    fn sizes_and_quantisers_are_checked() {
        let config = |width, height, qp| VideoConfig {
            width, height, qp, keyframe_interval: 30, fps: 30.0, color: None, threads: 1,
        };
        assert!(VideoEncoder::new(config(17, 32, 20)).is_err());
        assert!(VideoEncoder::new(config(8, 32, 20)).is_err());
        assert!(VideoEncoder::new(config(32, 32, 51)).is_err());
        assert!(VideoEncoder::new(config(32, 32, 20)).unwrap().encode(&[0; 100]).is_err());
    }
}
