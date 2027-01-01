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

use std::sync::atomic::{AtomicU16, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::Mutex;

use oc_bitstream::BitWriter;
use oc_hevc::contexts::*;
use oc_hevc::mc::{predict_from, Position, Scratch, Target};
use oc_hevc::residual::{last_sig_ctx, scan_order, CTX_IDX_MAP, SCAN_DIAG, SCAN_HORIZ, SCAN_VERT};
use oc_hevc::transform::{add_to_picture, dequantize, Coefficients, Kind};

use crate::cabac::Cabac;
use crate::progress::{Progress, Release};
use crate::kernels::{activity, difference, sad, transform_and_quantize, Pixel, Quantizer};
use crate::{Error, Result};

const CTB: usize = 32;

/// What the parameter sets of a stream say about its blocks.
#[derive(Clone, Debug)]
pub(crate) struct Layout {
    /// Side of the coding tree blocks: 16, 32 or 64.
    pub ctb: usize,
    /// Side of the smallest coding blocks, 8 or 16.
    pub min_cb: usize,
    /// Sides of the smallest and largest transform blocks.
    pub min_tb: usize,
    pub max_tb: usize,
    /// How often the transform blocks of blocks with intra prediction can be
    /// split, and whether those of others can.
    pub intra_splits: u32,
    pub inter_split: bool,
    /// Sides of coding blocks that could be coded as samples.
    pub pcm: Option<(usize, usize)>,
    pub strong_smoothing: bool,
    /// Coding blocks say whether they are coded without a transform and without
    /// any loss, and all of them are.
    pub lossless: bool,
}

const OWN_LAYOUT: Layout = Layout {
    ctb: CTB,
    min_cb: 16,
    min_tb: 4,
    max_tb: 32,
    intra_splits: 1,
    inter_split: false,
    pcm: None,
    strong_smoothing: false,
    lossless: false,
};
/// Samples around a reference picture that vectors can point to.
pub(crate) const PAD: usize = 80;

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
    /// Primaries, transfer and matrix as in H.273.
    pub color: Option<[u8; 3]>,
    /// Whether samples use all values; only said along with a colour.
    pub full_range: bool,
    /// 8 for the Main profile, or 10 for Main 10.
    pub bit_depth: u32,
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
    /// Of keyframes; the parameter sets have the one from the start.
    qp: i32,
    frames: usize,
    engine: Engine,
}

/// Codes pictures to the data of their rows of blocks.
pub(crate) struct Engine {
    width: usize,
    height: usize,
    pub bit_depth: u32,
    pub layout: Layout,
    pub planes: Planes,
    info: Info,
    /// The vectors of the picture before, as a start for the search.
    previous: Vec<u64>,
}

impl Engine {
    /// For pictures whose sides are multiples of the smallest coding block.
    pub fn new(width: usize, height: usize, bit_depth: u32, layout: Layout, threads: usize) -> Result<Engine> {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
        let threads = if threads == 0 { cores } else { threads.min(16) };
        let threads = threads.min(height.div_ceil(layout.ctb));
        Ok(Engine {
            planes: match bit_depth {
                8 => Planes::Eight(Buffers::new(width, height, threads)),
                10 => Planes::Ten(Buffers::new(width, height, threads)),
                _ => return Err(Error::InvalidDepth),
            },
            info: Info::new(width, height, layout.ctb),
            previous: vec![0; width / 8 * (height / 8)],
            width,
            height,
            bit_depth,
            layout,
        })
    }

    /// Codes the picture that was loaded. One without `reference` is intra only.
    pub fn code(&mut self, reference: bool, qp: i32) -> Vec<Vec<u8>> {
        self.info.progress.restart();
        let picture = Picture {
            width: self.width,
            height: self.height,
            keyframe: !reference,
            qp,
            depth: self.bit_depth,
            // The usual worth of a bit in absolute differences.
            lambda: (0.57 * 2f32.powf((qp - 12) as f32 / 3.0)).sqrt() * (1 << (self.bit_depth - 8)) as f32,
            layout: &self.layout,
            previous: &self.previous,
            info: &self.info,
        };
        let rows = match &mut self.planes {
            Planes::Eight(planes) => code_picture(planes, &picture),
            Planes::Ten(planes) => code_picture(planes, &picture),
        };
        for (to, from) in self.previous.iter_mut().zip(&self.info.cells) {
            *to = from.load(Relaxed);
        }
        rows
    }
}

pub(crate) enum Planes {
    Eight(Buffers<u8>),
    Ten(Buffers<u16>),
}

pub(crate) struct Buffers<T> {
    source: [Plane<T>; 3],
    current: [Plane<T>; 3],
    reference: [Plane<T>; 3],
    /// Luma of the source and of the reference in bytes, if samples have more
    /// bits: the search for motion is faster in them.
    bytes: Option<[Plane<u8>; 2]>,
    /// One for each thread.
    spaces: Vec<Mutex<Space<T>>>,
}

/// Memory that a thread uses from block to block.
struct Space<T> {
    scratch: Scratch,
    /// A prediction that is tried out.
    block: [T; 1024],
    bytes: [u8; 1024],
    residual: [i16; 1024],
    /// The quantised coefficients of each component, in raster order. Those of a
    /// component without any have no meaning.
    levels: [[i16; 1024]; 3],
    /// What the inverse transform takes; zero in between.
    scaled: [i16; 1024],
}

impl<T: Pixel> Buffers<T> {
    fn new(width: usize, height: usize, threads: usize) -> Buffers<T> {
        let planes = || [Plane::new(width, height), Plane::new(width / 2, height / 2), Plane::new(width / 2, height / 2)];
        let space = || Space {
            scratch: Scratch::default(),
            block: [T::default(); 1024],
            bytes: [0; 1024],
            residual: [0; 1024],
            levels: [[0; 1024]; 3],
            scaled: [0; 1024],
        };
        Buffers {
            source: planes(),
            current: planes(),
            reference: planes(),
            bytes: (std::mem::size_of::<T>() > 1).then(|| [(); 2].map(|_| Plane::new(width, height))),
            spaces: (0..threads).map(|_| Mutex::new(space())).collect(),
        }
    }

    /// Takes a picture of `w` by `h` luma samples, whose planes have no gaps.
    pub fn load(&mut self, [luma, cb, cr]: [&[T]; 3], w: usize, h: usize) {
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
    }

    /// [`Buffers::load`] for planes that follow each other.
    fn load_all(&mut self, yuv: &[T], w: usize, h: usize) {
        let (luma, chroma) = yuv.split_at(w * h);
        let (cb, cr) = chroma.split_at(w * h / 4);
        self.load([luma, cb, cr], w, h);
    }

    pub fn made(&self, w: usize, h: usize) -> Vec<T> {
        let mut out = Vec::with_capacity(w * h * 3 / 2);
        for (plane, (w, h)) in self.reference.iter().zip([(w, h), (w / 2, h / 2), (w / 2, h / 2)]) {
            for y in 0..h {
                out.extend_from_slice(&plane.data[plane.at(0, y as isize)..][..w]);
            }
        }
        out
    }
}

/// Samples with [`PAD`] more on each side.
#[derive(Clone, Default)]
pub(crate) struct Plane<T> {
    pub data: Vec<T>,
    pub width: usize,
    pub height: usize,
    pub stride: usize,
}

impl<T: Pixel> Plane<T> {
    pub fn new(width: usize, height: usize) -> Plane<T> {
        let stride = width + 2 * PAD;
        Plane { data: vec![T::default(); stride * (height + 2 * PAD)], width, height, stride }
    }

    #[inline(always)]
    pub fn at(&self, x: isize, y: isize) -> usize {
        ((y + PAD as isize) * self.stride as isize + x + PAD as isize) as usize
    }

    /// Repeats the samples at the edges outwards.
    pub fn extend(&mut self) {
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
/// A transform block begins at the left or upper edge.
const LEFT_EDGE: u64 = 1 << 37;
const TOP_EDGE: u64 = 1 << 38;
const MODE_SHIFT: u32 = 40;
/// The logarithm of the side of the coding block, less three.
const SIZE_SHIFT: u32 = 46;

fn side(size: usize) -> u64 {
    ((size.trailing_zeros() - 3) as u64) << SIZE_SHIFT
}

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
    lines: [Vec<AtomicU16>; 3],
    line_w: [usize; 3],
    progress: Progress,
    /// Context models after the second block of each row.
    models: Vec<Mutex<Option<[oc_hevc::cabac::ContextModel; NUM_CONTEXTS]>>>,
}

impl Info {
    fn new(width: usize, height: usize, ctb: usize) -> Info {
        let rows = height.div_ceil(ctb);
        let line_w = [width, width / 2, width / 2];
        Info {
            cells_w: width / 8,
            cells: (0..width / 8 * (height / 8)).map(|_| AtomicU64::new(0)).collect(),
            lines: line_w.map(|w| (0..w * rows).map(|_| AtomicU16::new(0)).collect()),
            line_w,
            progress: Progress::new(rows),
            models: (0..rows).map(|_| Mutex::new(None)).collect(),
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
        Ok(VideoEncoder {
            qp: config.qp,
            frames: 0,
            engine: Engine::new(width, height, config.bit_depth, OWN_LAYOUT, config.threads)?,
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
        match &mut self.engine.planes {
            Planes::Eight(planes) if yuv.len() >= self.config.width * self.config.height * 3 / 2 => {
                planes.load_all(yuv, self.config.width, self.config.height)
            }
            Planes::Eight(_) => return Err(Error::InputTooShort),
            Planes::Ten(_) => return Err(Error::InvalidDepth),
        }
        Ok(self.next())
    }

    /// The same for an encoder with 10 bits.
    pub fn encode_words(&mut self, yuv: &[u16]) -> Result<EncodedFrame> {
        match &mut self.engine.planes {
            Planes::Ten(planes) if yuv.len() >= self.config.width * self.config.height * 3 / 2 => {
                planes.load_all(yuv, self.config.width, self.config.height)
            }
            Planes::Ten(_) => return Err(Error::InputTooShort),
            Planes::Eight(_) => return Err(Error::InvalidDepth),
        }
        Ok(self.next())
    }

    fn next(&mut self) -> EncodedFrame {
        let since_key = self.frames % self.config.keyframe_interval.max(1);
        self.frames += 1;
        let keyframe = since_key == 0;
        let qp = self.qp + !keyframe as i32;
        let rows = self.engine.code(!keyframe, qp);
        let nal = slice_nal(keyframe, since_key as u32, qp - self.config.qp, &rows);
        EncodedFrame { nal, keyframe }
    }

    /// The picture that a decoder shows for the last one that was coded, in the
    /// layout of the input.
    pub fn reconstruction(&self) -> Vec<u16> {
        let (w, h) = (self.config.width, self.config.height);
        match &self.engine.planes {
            Planes::Eight(planes) => planes.made(w, h).into_iter().map(u16::from).collect(),
            Planes::Ten(planes) => planes.made(w, h),
        }
    }

    fn profile(&self, w: &mut BitWriter) {
        w.u(0, 2); // general_profile_space
        w.flag(false); // general_tier_flag
        // general_profile_idc and what it is compatible with: Main and Main 10,
        // or only the latter.
        let ten = self.config.bit_depth > 8;
        w.u(1 + ten as u32, 5);
        w.u(if ten { 0x2000_0000 } else { 0x6000_0000 }, 32);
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
        w.ue(self.config.bit_depth - 8); // bit_depth_luma_minus8
        w.ue(self.config.bit_depth - 8); // bit_depth_chroma_minus8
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
            w.flag(self.config.full_range); // video_full_range_flag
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

pub(crate) fn nal(kind: u8, mut w: BitWriter) -> Vec<u8> {
    w.trailing();
    let mut out = vec![kind << 1, 1];
    out.extend_from_slice(&oc_bitstream::rbsp::rbsp_to_ebsp(&w.into_bytes()));
    out
}

/// One slice with the data of all rows.
fn slice_nal(keyframe: bool, poc: u32, qp_delta: i32, rows: &[Vec<u8>]) -> Vec<u8> {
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
    write_slice(if keyframe { 19 } else { 1 }, w, rows)
}

/// A slice whose header has come to the entry points.
pub(crate) fn write_slice(kind: u8, mut w: BitWriter, rows: &[Vec<u8>]) -> Vec<u8> {
    // Emulation prevention counts in the entry points. The data of a row ends
    // with a byte that is not zero, so each can be escaped for itself.
    let rows: Vec<Vec<u8>> = rows.iter().map(|row| oc_bitstream::rbsp::rbsp_to_ebsp(row)).collect();
    let entries = &rows[..rows.len() - 1];
    w.ue(entries.len() as u32); // num_entry_point_offsets
    if let Some(longest) = entries.iter().map(Vec::len).max() {
        let bits = (32 - (longest as u32 - 1).leading_zeros()).max(1);
        w.ue(bits - 1); // offset_len_minus1
        for row in entries {
            w.u(row.len() as u32 - 1, bits);
        }
    }
    let mut out = nal(kind, w);
    out.extend(rows.into_iter().flatten());
    out
}

/// Codes all rows and filters the result. Returns the data of each row.
fn code_picture<T: Pixel>(planes: &mut Buffers<T>, picture: &Picture) -> Vec<Vec<u8>> {
    let Buffers { source, current, reference, bytes, spaces } = planes;
    if let (Some([to, _]), false) = (&mut *bytes, picture.keyframe) {
        to_bytes(&source[0], to, picture.depth, spaces.len());
    }
    let shared = Shared { picture, source, reference, bytes: bytes.as_ref() };
    let ctb = picture.layout.ctb;
    let rows = picture.height.div_ceil(ctb);
    // The part of the picture that each row writes to.
    let strides = [0, 1, 2].map(|c| current[c].stride);
    let [y, u, v] = &mut *current;
    let parts: Vec<_> = split_rows(y, ctb)
        .zip(split_rows(u, ctb / 2))
        .zip(split_rows(v, ctb / 2))
        .map(|((y, u), v)| Mutex::new(Some([y, u, v])))
        .collect();
    let edges: Vec<_> = (1..rows).map(|_| Mutex::new([None, None])).collect();
    let results: Vec<_> = (0..rows).map(|_| Mutex::new(Vec::new())).collect();
    let next = AtomicUsize::new(0);
    let work = |thread: usize| {
        let _release = Release(&picture.info.progress);
        let mut space = spaces[thread].lock().unwrap_or_else(|space| space.into_inner());
        loop {
            let row = next.fetch_add(1, Relaxed);
            let Some(part) = parts.get(row) else { break };
            let part = part.lock().unwrap().take().expect("each row is taken once");
            let mut row_coder = Row::new(&shared, row, part, strides, &mut space);
            row_coder.code();
            let Row { cabac, part, .. } = row_coder;
            *results[row].lock().unwrap() = cabac.finish();
            finish_row(picture, row, part, strides, &edges);
        }
    };
    std::thread::scope(|scope| {
        for thread in 1..spaces.len() {
            let work = &work;
            scope.spawn(move || work(thread));
        }
        work(0);
    });
    drop((parts, edges));
    for plane in &mut *current {
        plane.extend();
    }
    std::mem::swap(current, reference);
    if let Some([_, to]) = bytes {
        to_bytes(&reference[0], to, picture.depth, spaces.len());
    }
    results.into_iter().map(|data| data.into_inner().unwrap()).collect()
}

/// The upper eight bits of all samples, rounded.
fn to_bytes<T: Pixel>(from: &Plane<T>, to: &mut Plane<u8>, depth: u32, threads: usize) {
    let (shift, part) = (depth - 8, from.data.len().div_ceil(threads));
    std::thread::scope(|scope| {
        for (to, from) in to.data.chunks_mut(part).zip(from.data.chunks(part)) {
            scope.spawn(move || {
                for (to, v) in to.iter_mut().zip(from) {
                    *to = ((v.wide() + (1 << shift >> 1)) >> shift).min(255) as u8;
                }
            });
        }
    });
}

pub(crate) fn split_rows<T: Pixel>(plane: &mut Plane<T>, height: usize) -> impl Iterator<Item = &mut [T]> {
    let (stride, rows) = (plane.stride, plane.height);
    plane.data[PAD * stride..(PAD + rows) * stride].chunks_mut(height * stride)
}

pub(crate) fn chroma_qp(qp: i32) -> i32 {
    const TABLE: [i32; 13] = [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37];
    match qp {
        ..=29 => qp,
        30..=42 => TABLE[qp as usize - 30],
        _ => qp - 6,
    }
}

/// The same for all rows of a picture.
struct Picture<'a> {
    width: usize,
    height: usize,
    keyframe: bool,
    /// Without the offset for more than eight bits.
    qp: i32,
    depth: u32,
    lambda: f32,
    layout: &'a Layout,
    previous: &'a [u64],
    info: &'a Info,
}

impl Picture<'_> {
    /// Quantiser of a component, with that offset.
    fn scaled_qp(&self, c: usize) -> i32 {
        6 * (self.depth as i32 - 8) + if c == 0 { self.qp } else { chroma_qp(self.qp) }
    }

    /// What a step of eight bits is.
    fn unit(&self) -> u32 {
        1 << (self.depth - 8)
    }
}

struct Shared<'a, T> {
    picture: &'a Picture<'a>,
    source: &'a [Plane<T>; 3],
    reference: &'a [Plane<T>; 3],
    bytes: Option<&'a [Plane<u8>; 2]>,
}

impl<'a, T> std::ops::Deref for Shared<'a, T> {
    type Target = Picture<'a>;

    fn deref(&self) -> &Picture<'a> {
        self.picture
    }
}

/// Codes one row of coding tree blocks.
struct Row<'a, 's, T> {
    s: &'a Shared<'a, T>,
    row: usize,
    /// Luma line at which the row begins.
    top: usize,
    /// Its part of the picture, with the padding at the sides.
    part: [&'a mut [T]; 3],
    strides: [usize; 3],
    cabac: Cabac,
    space: &'s mut Space<T>,
}

impl<'a, 's, T: Pixel> Row<'a, 's, T> {
    fn new(
        s: &'a Shared<'a, T>,
        row: usize,
        part: [&'a mut [T]; 3],
        strides: [usize; 3],
        space: &'s mut Space<T>,
    ) -> Self {
        let models = init_contexts(if s.keyframe { 0 } else { 1 }, s.qp);
        Row { s, row, top: row * s.layout.ctb, part, strides, cabac: Cabac::new(models), space }
    }

    fn code(&mut self) {
        let info = self.s.info;
        let ctb = self.s.layout.ctb;
        let cols = self.s.width.div_ceil(ctb);
        for col in 0..cols {
            if self.row > 0 {
                let needed = (col + 2).min(cols);
                info.progress.wait_for(self.row - 1, needed);
                if col == 0 && cols > 1 {
                    if let Some(models) = info.models[self.row - 1].lock().unwrap().take() {
                        self.cabac.models = models;
                    }
                }
            }
            self.tree(col * ctb, self.top, ctb);
            let last = col + 1 == cols;
            self.cabac.terminate(last && self.top + ctb >= self.s.height); // end_of_slice_segment_flag
            if col == 1 {
                *info.models[self.row].lock().unwrap() = Some(self.cabac.models);
            }
            self.publish(col * ctb);
            info.progress.advance(self.row, col + 1);
        }
        if self.top + ctb < self.s.height {
            self.cabac.terminate(true); // end_of_subset_one_bit
        }
    }

    /// Hands the last line of a coding tree block to the row below.
    fn publish(&self, x: usize) {
        let ctb = self.s.layout.ctb;
        if self.top + ctb >= self.s.height {
            return;
        }
        for c in 0..3 {
            let sub = (c > 0) as usize;
            let (x, size) = (x >> sub, ctb >> sub);
            let width = self.s.info.line_w[c];
            let line = &self.s.info.lines[c][self.row * width..][..width];
            let end = (x + size).min(width);
            let from = &self.part[c][(size - 1) * self.strides[c] + PAD + x..];
            for (to, &v) in line[x..end].iter().zip(from) {
                to.store(v.wide(), Relaxed);
            }
        }
    }

    /// Whether the block at (x, y) is decoded before the one at (cx, cy).
    fn available(&self, cx: usize, cy: usize, x: isize, y: isize) -> bool {
        if x < 0 || y < 0 || x as usize >= self.s.width || y as usize >= self.s.height {
            return false;
        }
        let (x, y) = (x as usize, y as usize);
        let ctb = self.s.layout.ctb;
        let bottom = self.top + ctb;
        if y >= bottom {
            return false;
        }
        if y < self.top {
            return x / ctb <= cx / ctb + 1;
        }
        if x / ctb != cx / ctb {
            return x < cx;
        }
        // In the order of the quadtree.
        let order = |x: usize, y: usize| {
            let (x, y) = (x % ctb / 8, y % ctb / 8);
            let spread = |v: usize| v & 1 | (v & 2) << 1 | (v & 4) << 2;
            spread(x) | spread(y) << 1
        };
        order(x, y) < order(cx, cy)
    }

    /// The cell at (x, y) if it is decoded before the block at (cx, cy).
    fn neighbour(&self, cx: usize, cy: usize, x: isize, y: isize) -> Option<u64> {
        self.available(cx, cy, x, y).then(|| self.s.info.cell(x as usize, y as usize))
    }

    /// The part of the quadtree for `size` by `size` samples.
    fn tree(&mut self, x: usize, y: usize, size: usize) {
        let layout = self.s.layout;
        let fits = x + size <= self.s.width && y + size <= self.s.height;
        let mut choice = None;
        if fits && size == 32 && layout.max_tb == 32 {
            choice = self.choose_size(x, y);
        }
        let whole = fits && (size <= 16 || choice.is_some());
        if fits && size > layout.min_cb {
            let deeper = |cell: Option<u64>| cell.is_some_and(|cell| (cell >> SIZE_SHIFT & 3) < side(size) >> SIZE_SHIFT);
            let left = deeper(self.neighbour(x, y, x as isize - 1, y as isize)) as usize;
            let above = deeper(self.neighbour(x, y, x as isize, y as isize - 1)) as usize;
            self.cabac.bin(SPLIT_CU + left + above, !whole);
        }
        if !whole {
            let half = size / 2;
            for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
                if x + dx < self.s.width && y + dy < self.s.height {
                    self.tree(x + dx, y + dy, half);
                }
            }
            return;
        }
        match (choice, size) {
            (Some(Choice::Inter(mv)), _) => self.inter_block(x, y, 32, mv),
            (Some(Choice::Intra), _) => self.intra_block(x, y, 32),
            (None, 16) => self.small_block::<16>(x, y),
            (None, _) => self.small_block::<8>(x, y),
        }
    }

    /// Whether to code 32x32 samples as one block, and how, or as four.
    fn choose_size(&mut self, x: usize, y: usize) -> Option<Choice> {
        let source = &self.s.source[0];
        if self.s.keyframe {
            // Flat areas, by how much each quarter differs from its mean.
            let quarters = [(0, 0), (16, 0), (0, 16), (16, 16)];
            let busy = quarters.iter().any(|(dx, dy)| texture_of(source, x + dx, y + dy) > 16 * 16 * 3 / 2 * self.s.unit());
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
        let texture = (0..4).map(|i| texture_of(source, x + i % 2 * 16, y + i / 2 * 16)).sum::<u32>();
        if parts + self.s.lambda * 4.0 < cost || cost > texture as f32 {
            return None;
        }
        Some(Choice::Inter(mv))
    }

    fn small_block<const N: usize>(&mut self, x: usize, y: usize) {
        if self.s.keyframe {
            self.intra_block(x, y, N);
            return;
        }
        let (mv, cost) = self.search::<N>(x, y);
        // Where the picture before does not help, as with what was hidden.
        let texture = if N == 16 { texture_of(&self.s.source[0], x, y) as f32 } else { 0.0 };
        if cost > texture * 0.7 + 200.0 * self.s.unit() as f32 && cost > self.intra_cost(x, y, N) {
            self.intra_block(x, y, N);
        } else {
            self.inter_block(x, y, N, mv);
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

    /// The difference to a place of the reference picture, or a larger number than
    /// `limit`.
    fn whole_sad<const N: usize>(&self, x: usize, y: usize, mv: Mv, limit: u32) -> u32 {
        if let Some([source, reference]) = self.s.bytes {
            let unit = self.s.unit();
            return whole_sad::<u8, N>(source, reference, x, y, mv, limit / unit).saturating_mul(unit);
        }
        whole_sad::<T, N>(&self.s.source[0], &self.s.reference[0], x, y, mv, limit)
    }

    /// Follows the difference downhill, in whole samples.
    fn search_whole<const N: usize>(&self, x: usize, y: usize, start: Mv) -> (Mv, u32) {
        let start = self.clamp(x, y, N, [start[0] & !3, start[1] & !3]);
        let mut best = (start, self.whole_sad::<N>(x, y, start, u32::MAX));
        let good = (N * N) as u32 * self.s.unit();
        let mut step = if best.1 < good { 4 } else if N == 32 { 32 } else { 8 };
        while step >= 4 {
            for _ in 0..8 {
                let [mx, my] = best.0;
                let before = best;
                for [dx, dy] in [[step, 0], [-step, 0], [0, step], [0, -step]] {
                    let mv = self.clamp(x, y, N, [mx + dx, my + dy]);
                    if mv != [mx, my] {
                        let sad = self.whole_sad::<N>(x, y, mv, best.1);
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
    fn search<const N: usize>(&mut self, x: usize, y: usize) -> (Mv, f32) {
        let (predictors, merge) = self.candidates(x, y, N);
        let lambda = self.s.lambda;
        let mut best = ([0; 2], f32::MAX);
        for (index, &mv) in merge.iter().enumerate() {
            if self.clamp(x, y, N, mv) != mv || (index == 1 && mv == merge[0]) {
                continue;
            }
            let cost = self.exact_sad::<N>(x, y, mv) + lambda * (1 + index) as f32;
            if cost < best.1 {
                best = (mv, cost);
            }
        }
        // Good enough to leave it at that.
        let good = if self.s.layout.lossless { 0.02 } else { 0.7 * self.s.unit() as f32 };
        if best.1 < (N * N) as f32 * good {
            return best;
        }
        let before = unpack(self.s.previous[y / 8 * self.s.info.cells_w + x / 8]);
        let mut starts = [best.0, predictors[0], predictors[1], before, [0; 2]];
        let mut start = (starts[0], u32::MAX);
        for i in 0..starts.len() {
            starts[i] = self.clamp(x, y, N, [starts[i][0] & !3, starts[i][1] & !3]);
            if !starts[..i].contains(&starts[i]) {
                let sad = self.whole_sad::<N>(x, y, starts[i], start.1);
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
        // The differences one sample to each side tell about where between the
        // samples the best place is, for a parabola through them.
        let [mx, my] = whole;
        let side = |dx: i16, dy: i16| self.whole_sad::<N>(x, y, self.clamp(x, y, N, [mx + dx, my + dy]), u32::MAX) as f32;
        let quarters = |a: f32, b: f32| {
            let bend = a + b - 2.0 * sad as f32;
            if bend <= 0.0 { 0 } else { (2.0 * (a - b) / bend).round() as i16 }
        };
        let offset = [quarters(side(-4, 0), side(4, 0)), quarters(side(0, -4), side(0, 4))];
        let mut tried = [whole; 10];
        let mut count = 1;
        let mut attempt = |row: &mut Self, mv: Mv, found: &mut (Mv, f32)| {
            let mv = row.clamp(x, y, N, mv);
            if !tried[..count].contains(&mv) {
                tried[count] = mv;
                count += 1;
                let cost = row.exact_sad::<N>(x, y, mv) + rate(mv);
                if cost < found.1 {
                    *found = (mv, cost);
                }
            }
        };
        attempt(self, [mx + offset[0], my + offset[1]], &mut found);
        for _ in 0..2 {
            let [mx, my] = found.0;
            for [dx, dy] in [[1, 0], [-1, 0], [0, 1], [0, -1]] {
                attempt(self, [mx + dx, my + dy], &mut found);
            }
            if found.0 == [mx, my] {
                break;
            }
        }
        if found.1 < best.1 {
            best = found;
        }
        best
    }

    /// The difference to a prediction between whole samples.
    fn exact_sad<const N: usize>(&mut self, x: usize, y: usize, mv: Mv) -> f32 {
        if mv[0] & 3 == 0 && mv[1] & 3 == 0 {
            return self.whole_sad::<N>(x, y, mv, u32::MAX) as f32;
        }
        if let Some([source, reference]) = self.s.bytes {
            let Space { scratch, bytes, .. } = &mut *self.space;
            predict(reference, false, 8, x, y, N, mv, scratch, bytes, N);
            let from = &source.data[source.at(x as isize, y as isize)..];
            return (sad::<u8, N>(from, source.stride, bytes, N, u32::MAX) * self.s.unit()) as f32;
        }
        let source = &self.s.source[0];
        let Space { scratch, block, .. } = &mut *self.space;
        predict(&self.s.reference[0], false, self.s.depth, x, y, N, mv, scratch, block, N);
        sad::<T, N>(&source.data[source.at(x as isize, y as isize)..], source.stride, block, N, u32::MAX) as f32
    }

    fn inter_block(&mut self, x: usize, y: usize, size: usize, mv: Mv) {
        let [left, above] = [(1, 0), (0, 1)].map(|(dx, dy)| {
            let cell = self.neighbour(x, y, x as isize - dx, y as isize - dy);
            cell.is_some_and(|cell| cell & SKIPPED != 0) as usize
        });
        let (predictors, merge) = self.candidates(x, y, size);
        let log2 = size.trailing_zeros();
        self.predict_inter(x, y, size, mv);
        let any = [0, 1, 2].map(|c| {
            let sub = (c > 0) as usize;
            self.residual(c, x >> sub, y >> sub, size >> sub, false)
        });
        let coded = any != [false; 3];
        let index = merge.iter().position(|&known| known == mv);
        let skip = !coded && index.is_some();
        self.bypass_flag();
        self.cabac.bin(CU_SKIP + left + above, skip);
        let mut cell = INTER | pack(mv) | side(size);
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
        self.s.info.mark(x, y, size, if any[0] { CODED } else { 0 });
        if !coded {
            return;
        }
        let layout = self.s.layout;
        if layout.inter_split && size <= layout.max_tb && size > layout.min_tb {
            self.cabac.bin(SPLIT_TRANSFORM + 5 - log2 as usize, false);
        }
        self.cabac.bin(CBF_CHROMA, any[1]);
        self.cabac.bin(CBF_CHROMA, any[2]);
        if any[1] || any[2] {
            self.cabac.bin(CBF_LUMA + 1, any[0]);
        }
        for c in (0..3).filter(|&c| any[c]) {
            let sub = (c > 0) as usize;
            coefficients(&mut self.cabac, &self.space.levels[c], log2 - sub as u32, c, SCAN_DIAG);
            self.add_residual(c, x >> sub, y >> sub, size >> sub);
        }
    }

    /// `cu_transquant_bypass_flag`, where the stream has it.
    fn bypass_flag(&mut self) {
        if self.s.layout.lossless {
            self.cabac.bin(TRANSQUANT, true);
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
        for c in 0..3 {
            let sub = (c > 0) as usize;
            let (x, y, n) = (x >> sub, y >> sub, size >> sub);
            let at = self.at(c, x, y);
            let to = &mut self.part[c][at..];
            predict(&self.s.reference[c], c > 0, self.s.depth, x, y, n, mv, &mut self.space.scratch, to, self.strides[c]);
        }
    }

    // -------------------------------------------------------------- Intra

    /// The samples around a block (8.4.4.2.2): from the lowest at the left up to
    /// the corner, and on to the right.
    fn around(&self, c: usize, x: usize, y: usize, n: usize) -> [T; 129] {
        let sub = (c > 0) as usize;
        let mut line = [T::narrow(1 << (self.s.depth - 1)); 129];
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
    fn sample(&self, c: usize, x: isize, y: isize) -> T {
        let top = (self.top >> (c > 0) as usize) as isize;
        if y < top {
            let width = self.s.info.line_w[c];
            return T::narrow(self.s.info.lines[c][(self.row - 1) * width + x as usize].load(Relaxed));
        }
        self.part[c][(y - top) as usize * self.strides[c] + PAD + x as usize]
    }

    #[inline(always)]
    fn at(&self, c: usize, x: usize, y: usize) -> usize {
        (y - (self.top >> (c > 0) as usize)) * self.strides[c] + PAD + x
    }

    /// The best mode for luma, from the samples of the source around it.
    fn choose_mode(&mut self, x: usize, y: usize, n: usize) -> (u8, u32) {
        let line = self.around(0, x, y, n);
        let filtered = self.smooth(&line, n);
        let source = &self.s.source[0];
        let from = &source.data[source.at(x as isize, y as isize)..];
        let block = &mut self.space.block;
        let depth = self.s.depth;
        let mut cost = |mode: u8| {
            let line = if uses_smooth(mode, n) { &filtered } else { &line };
            predict_intra(line, n, mode, true, depth, block);
            let sad = match n {
                8 => sad::<T, 8>(from, source.stride, block, n, u32::MAX),
                16 => sad::<T, 16>(from, source.stride, block, n, u32::MAX),
                _ => sad::<T, 32>(from, source.stride, block, n, u32::MAX),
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
        if best.1 > (n * n) as u32 / 2 * self.s.unit() {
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

    /// The samples around a luma block for the modes that take them smoothed.
    fn smooth(&self, line: &[T; 129], n: usize) -> [T; 129] {
        let at = |i: usize| line[i].wide() as i32;
        let limit = 1 << (self.s.depth - 5);
        let straight = |end: usize, middle: usize| (at(64) + at(end) - 2 * at(middle)).abs() < limit;
        if n == 32 && self.s.layout.strong_smoothing && straight(0, 32) && straight(128, 96) {
            // Straight lines between the corners.
            let mix = |i: usize, end: usize| T::narrow(((at(64) * (64 - i as i32) + at(end) * i as i32 + 32) >> 6) as u16);
            return std::array::from_fn(|k| if k <= 64 { mix(64 - k, 0) } else { mix(k - 64, 128) });
        }
        smooth(line, n)
    }

    fn intra_cost(&mut self, x: usize, y: usize, n: usize) -> f32 {
        // It takes more to code than motion does.
        self.choose_mode(x, y, n).1 as f32 * 1.1 + self.s.lambda * 12.0
    }

    fn intra_block(&mut self, x: usize, y: usize, size: usize) {
        self.bypass_flag();
        if !self.s.keyframe {
            let [left, above] = [(1, 0), (0, 1)].map(|(dx, dy)| {
                let cell = self.neighbour(x, y, x as isize - dx, y as isize - dy);
                cell.is_some_and(|cell| cell & SKIPPED != 0) as usize
            });
            self.cabac.bin(CU_SKIP + left + above, false);
            self.cabac.bin(PRED_MODE, true);
        }
        let layout = self.s.layout;
        if size == layout.min_cb {
            self.cabac.bin(PART_MODE, true);
        }
        if layout.pcm.is_some_and(|(min, max)| (min..=max).contains(&size)) {
            self.cabac.terminate(false); // pcm_flag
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

        let cell = INTRA | (mode as u64) << MODE_SHIFT | side(size);
        self.s.info.set(x, y, size, cell);
        // Smaller transforms follow edges, whose prediction is then closer.
        let may_split = layout.intra_splits > 0 && size > layout.min_tb;
        let split = may_split && size > 8 && cost > (size * size) as u32 * 5 / 2 * self.s.unit();
        let log2 = size.trailing_zeros();
        if may_split {
            self.cabac.bin(SPLIT_TRANSFORM + 5 - log2 as usize, split);
        }
        if !split {
            self.intra_unit(x, y, size, mode, 0);
            return;
        }
        // Whether any part has chroma is only known after coding them, so it
        // is said that they do, and each part tells for itself.
        self.cabac.bin(CBF_CHROMA, true);
        self.cabac.bin(CBF_CHROMA, true);
        for i in 0..4 {
            if layout.intra_splits > 1 && size / 2 > layout.min_tb {
                self.cabac.bin(SPLIT_TRANSFORM + 6 - log2 as usize, false);
            }
            self.intra_unit(x + i % 2 * size / 2, y + i / 2 * size / 2, size / 2, mode, 1);
        }
    }

    /// Predicts and codes a transform block.
    fn intra_unit(&mut self, x: usize, y: usize, size: usize, mode: u8, depth: usize) {
        let any = [0, 1, 2].map(|c| {
            let sub = (c > 0) as usize;
            let (x, y, n) = (x >> sub, y >> sub, size >> sub);
            let mut line = self.around(c, x, y, n);
            if c == 0 && uses_smooth(mode, n) {
                line = self.smooth(&line, n);
            }
            let at = self.at(c, x, y);
            let block = &mut self.space.block;
            predict_intra(&line, n, mode, c == 0, self.s.depth, block);
            for (row, block) in self.part[c][at..].chunks_mut(self.strides[c]).zip(block.chunks_exact(n).take(n)) {
                row[..n].copy_from_slice(block);
            }
            let any = self.residual(c, x, y, n, true);
            if any {
                self.add_residual(c, x, y, n);
            }
            any
        });
        self.cabac.bin(CBF_CHROMA + depth, any[1]);
        self.cabac.bin(CBF_CHROMA + depth, any[2]);
        self.cabac.bin(CBF_LUMA + (depth == 0) as usize, any[0]);
        self.s.info.mark(x, y, size, if any[0] { CODED } else { 0 });
        for (c, any) in any.into_iter().enumerate() {
            if any {
                let n = size >> (c > 0) as usize;
                let scan = match mode {
                    6..=14 if n == 4 || (n == 8 && c == 0) => SCAN_VERT,
                    22..=30 if n == 4 || (n == 8 && c == 0) => SCAN_HORIZ,
                    _ => SCAN_DIAG,
                };
                coefficients(&mut self.cabac, &self.space.levels[c], n.trailing_zeros(), c, scan);
            }
        }
    }

    // ----------------------------------------------------------- Residual

    /// Transforms and quantises what the prediction in the picture lacks, into the
    /// levels of the component. Whether there are any.
    fn residual(&mut self, c: usize, x: usize, y: usize, n: usize, intra: bool) -> bool {
        let source = &self.s.source[c];
        let from = &source.data[source.at(x as isize, y as isize)..];
        let made = &self.part[c][self.at(c, x, y)..];
        let Space { residual, levels, .. } = &mut *self.space;
        if self.s.layout.lossless {
            // Without a transform, the difference itself is coded.
            return difference(from, source.stride, made, self.strides[c], n, &mut levels[c]) != 0;
        }
        let sum = difference(from, source.stride, made, self.strides[c], n, residual);
        const SCALES: [u32; 6] = [26214, 23302, 20560, 18396, 16384, 14564];
        let qp = self.s.scaled_qp(c) as u32;
        let shift = 14 + qp / 6 + 15 - self.s.depth - n.trailing_zeros();
        let rounding = if intra { 171 } else { 85 } << (shift - 9);
        let by = Quantizer { scale: SCALES[qp as usize % 6], rounding, shift };
        transform_and_quantize(residual, n, self.s.depth, sum, by, &mut levels[c])
    }

    /// Adds what a decoder gets from the levels to the picture.
    fn add_residual(&mut self, c: usize, x: usize, y: usize, n: usize) {
        let (qp, depth) = (self.s.scaled_qp(c), self.s.depth);
        let log2 = n.trailing_zeros();
        let at = self.at(c, x, y);
        if self.s.layout.lossless {
            let source = &self.s.source[c];
            let from = source.data[source.at(x as isize, y as isize)..].chunks(source.stride);
            for (row, from) in self.part[c][at..].chunks_mut(self.strides[c]).zip(from).take(n) {
                row[..n].copy_from_slice(&from[..n]);
            }
            return;
        }
        let Space { levels, scaled, .. } = &mut *self.space;
        let (mut columns, mut rows) = (0, 0);
        for (y, row) in levels[c][..n * n].chunks_exact(n).enumerate() {
            for (x, four) in row.chunks_exact(4).enumerate() {
                if four == [0; 4] {
                    continue;
                }
                rows = y + 1;
                columns = columns.max(4 * x + 1 + four.iter().rposition(|&v| v != 0).unwrap_or(0));
                for (to, &level) in scaled[y * n + 4 * x..].iter_mut().zip(four) {
                    *to = dequantize(level as i32, qp, depth, log2, 16) as i16;
                }
            }
        }
        let block = Coefficients { levels: scaled, n, columns, rows };
        add_to_picture(block, Kind::Dct, depth, &mut self.part[c][at..], self.strides[c]);
    }
}

/// `residual_coding` (7.3.8.11) of a block that has at least one level.
fn coefficients(cabac: &mut Cabac, levels: &[i16; 1024], log2: u32, c: usize, scan: u8) {
    let n = 1usize << log2;
    let order = scan_order(log2, scan);
    let chroma = c > 0;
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

fn whole_sad<T: Pixel, const N: usize>(source: &Plane<T>, reference: &Plane<T>, x: usize, y: usize, mv: Mv, limit: u32) -> u32 {
    let from = source.at(x as isize, y as isize);
    let to = reference.at(x as isize + (mv[0] >> 2) as isize, y as isize + (mv[1] >> 2) as isize);
    sad::<T, N>(&source.data[from..], source.stride, &reference.data[to..], reference.stride, limit)
}

fn texture_of<T: Pixel>(plane: &Plane<T>, x: usize, y: usize) -> u32 {
    activity(&plane.data[plane.at(x as isize, y as isize)..], plane.stride)
}

/// Predicts `n` by `n` samples of a component from a vector in quarters of a
/// luma sample.
#[allow(clippy::too_many_arguments)]
fn predict<T: Pixel>(
    reference: &Plane<T>,
    chroma: bool,
    depth: u32,
    x: usize,
    y: usize,
    n: usize,
    mv: Mv,
    scratch: &mut Scratch,
    out: &mut [T],
    stride: usize,
) {
    let (shift, mask) = if chroma { (3, 7) } else { (2, 3) };
    let at = Position {
        x: (x + PAD) as isize + (mv[0] >> shift) as isize,
        y: (y + PAD) as isize + (mv[1] >> shift) as isize,
        fx: (mv[0] & mask) as usize,
        fy: (mv[1] & mask) as usize,
    };
    let plane = (&reference.data[..], reference.stride, reference.height + 2 * PAD);
    predict_from(plane, depth, at, (n, n), chroma, scratch, Target::Put, out, stride);
}

/// Whether the neighbours are smoothed for a luma block (8.4.4.2.3).
pub(crate) fn uses_smooth(mode: u8, n: usize) -> bool {
    if mode == 1 || n == 4 {
        return false;
    }
    let distance = if mode == 0 { 8 } else { mode.abs_diff(26).min(mode.abs_diff(10)) };
    distance > match n { 8 => 7, 16 => 1, _ => 0 }
}

pub(crate) fn smooth<T: Pixel>(line: &[T; 129], n: usize) -> [T; 129] {
    let mut out = *line;
    for (to, v) in out[1..4 * n].iter_mut().zip(line.windows(3)) {
        *to = T::narrow((v[0].wide() + 2 * v[1].wide() + v[2].wide() + 2) >> 2);
    }
    out
}

/// `line` goes from the lower left over the corner, at `2 * n`, to the upper
/// right (8.4.4.2.4 to 8.4.4.2.6).
pub(crate) fn predict_intra<T: Pixel>(line: &[T; 129], n: usize, mode: u8, luma: bool, depth: u32, out: &mut [T; 1024]) {
    match n {
        4 => predict_sized::<T, 4>(line, mode, luma, depth, out),
        8 => predict_sized::<T, 8>(line, mode, luma, depth, out),
        16 => predict_sized::<T, 16>(line, mode, luma, depth, out),
        _ => predict_sized::<T, 32>(line, mode, luma, depth, out),
    }
}

#[inline(always)]
fn predict_sized<T: Pixel, const N: usize>(
    line: &[T; 129],
    mode: u8,
    luma: bool,
    depth: u32,
    out: &mut [T; 1024],
) {
    let corner = 2 * N;
    let top: &[T; N] = line[corner + 1..][..N].try_into().unwrap();
    let left = |y: usize| line[corner - 1 - y].wide();
    let log2 = N.trailing_zeros();
    // Sums fit into 16 bits: 64 times a sample of ten.
    match mode {
        0 => {
            let (right, bottom) = (line[corner + 1 + N].wide(), left(N));
            for (y, out) in out.chunks_exact_mut(N).take(N).enumerate() {
                let start = left(y);
                let (above, below) = ((N - 1 - y) as u16, (y + 1) as u16 * bottom + N as u16);
                for x in 0..N {
                    let across = (N - 1 - x) as u16 * start + (x + 1) as u16 * right;
                    let sum = across.wrapping_add(above * top[x].wide()).wrapping_add(below);
                    out[x] = T::narrow(sum >> (log2 + 1));
                }
            }
        }
        1 => {
            let sum: u32 = (0..N).map(|i| top[i].wide() as u32 + left(i) as u32).sum();
            let mean = ((sum + N as u32) >> (log2 + 1)) as u16;
            out[..N * N].fill(T::narrow(mean));
            if luma && N < 32 {
                for i in 1..N {
                    out[i] = T::narrow((top[i].wide() + 3 * mean + 2) >> 2);
                    out[i * N] = T::narrow((left(i) + 3 * mean + 2) >> 2);
                }
                out[0] = T::narrow((left(0) + 2 * mean + top[0].wide() + 2) >> 2);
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
            // One more, which has no weight.
            let mut reference = [T::default(); 98];
            let zero = 32;
            for i in 0..=if angle < 0 { N } else { 2 * N } {
                reference[zero + i] = main(i);
            }
            let last = (N as i32 * angle) >> 5;
            if last < -1 {
                let inverse = (8192.0 / angle as f64).round() as i32;
                for i in last..0 {
                    reference[(zero as i32 + i) as usize] = side(((i * inverse + 128) >> 8) as usize);
                }
            }
            for (i, out) in out.chunks_exact_mut(N).take(N).enumerate() {
                let position = (i as i32 + 1) * angle;
                let (whole, part) = (position >> 5, (position & 31) as u16);
                let from = &reference[(zero as i32 + 1 + whole) as usize..][..N + 1];
                for k in 0..N {
                    let sum = (32 - part) * from[k].wide() + part * from[k + 1].wide();
                    out[k] = T::narrow((sum + 16) >> 5);
                }
            }
            if !vertical {
                for y in 0..N {
                    for x in y + 1..N {
                        out.swap(y * N + x, x * N + y);
                    }
                }
            }
            if angle == 0 && luma && N < 32 {
                let start = main(1).wide() as i32;
                for i in 0..N {
                    let off = (side(i + 1).wide() as i32 - line[corner].wide() as i32) >> 1;
                    let v = T::narrow((start + off).clamp(0, (1 << depth) - 1) as u16);
                    out[if vertical { i * N } else { i }] = v;
                }
            }
        }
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

/// Lines at the lower end of a row that filtering the row below can still change.
const TAIL: usize = 4;

/// What two rows of blocks have at the edge between them: the last [`TAIL`] lines
/// of the upper one, and as many of the lower one.
type Edge<'a, T> = [Option<[&'a mut [T]; 3]>; 2];

/// Filters a row of blocks that is complete (8.7.2). The vertical edges of all
/// samples come before the horizontal ones, which for the edge to another row
/// takes both: whoever finishes later does it.
fn finish_row<'a, T: Pixel>(
    picture: &Picture,
    row: usize,
    part: [&'a mut [T]; 3],
    strides: [usize; 3],
    edges: &[Mutex<Edge<'a, T>>],
) {
    let ctb = picture.layout.ctb;
    let top = row * ctb;
    let lines = ctb.min(picture.height - top);
    // What is coded without loss is not filtered.
    let filtered = if picture.layout.lossless { 0 } else { 3 };
    for c in 0..filtered {
        let filter = Filter::new(picture, c, strides[c]);
        for y in (top..top + lines).step_by(8) {
            filter.vertical(part[c], y, y - top);
        }
        for y in (top..top + lines).step_by(filter.step).skip(1) {
            filter.horizontal(part[c], y, (y - top) >> filter.sub);
        }
    }
    // The parts at both ends, for the neighbours.
    let last = row == edges.len();
    let mut c = 0;
    let [a, b, c] = part.map(|part| {
        let size = TAIL * strides[c];
        c += 1;
        let (head, rest) = part.split_at_mut(size);
        let tail = if last { None } else { Some(rest.split_at_mut(rest.len() - size).1) };
        (Some(head), tail)
    });
    if row > 0 {
        meet(picture, row, strides, &edges[row - 1], 1, [a.0, b.0, c.0]);
    }
    if !last {
        meet(picture, row + 1, strides, &edges[row], 0, [a.1, b.1, c.1]);
    }
}

/// Leaves lines at the upper edge of a row, or filters it if the others are
/// there already.
fn meet<'a, T: Pixel>(
    picture: &Picture,
    row: usize,
    strides: [usize; 3],
    edge: &Mutex<Edge<'a, T>>,
    side: usize,
    lines: [Option<&'a mut [T]>; 3],
) {
    let [Some(y), Some(u), Some(v)] = lines else { return };
    let mut edge = edge.lock().unwrap();
    edge[side] = Some([y, u, v]);
    let [Some(above), Some(below)] = &mut *edge else { return };
    if picture.layout.lossless {
        return;
    }
    for c in 0..3 {
        let filter = Filter::new(picture, c, strides[c]);
        let half = TAIL * strides[c];
        let mut both = [&above[c][..half], &below[c][..half]].concat();
        filter.horizontal(&mut both, row * picture.layout.ctb, TAIL);
        above[c][..half].copy_from_slice(&both[..half]);
        below[c][..half].copy_from_slice(&both[half..]);
    }
}

/// Filters the edges of one component.
struct Filter<'a> {
    picture: &'a Picture<'a>,
    chroma: bool,
    sub: usize,
    stride: usize,
    /// Luma samples from edge to edge: 8 luma or 8 chroma samples.
    step: usize,
    qp: i32,
}

impl<'a> Filter<'a> {
    fn new(picture: &'a Picture<'a>, c: usize, stride: usize) -> Filter<'a> {
        let sub = (c > 0) as usize;
        let qp = if c == 0 { picture.qp } else { chroma_qp(picture.qp) };
        Filter { picture, chroma: c > 0, sub, stride, step: 8 << sub, qp }
    }

    /// How strongly to filter the 8 luma samples of an edge from (x, y) on.
    fn strength(&self, x: usize, y: usize, vertical: bool) -> i32 {
        let info = self.picture.info;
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
        (!self.chroma && ((here | there) & CODED != 0 || apart)) as i32
    }

    fn filter<T: Pixel>(&self, data: &mut [T], at: usize, across: usize, along: usize, strength: i32) {
        let depth = self.picture.depth;
        if self.chroma {
            filter_chroma(data, at, across, along, 8 >> self.sub, self.qp, depth);
        } else {
            for half in 0..2 {
                filter_luma(data, at + half * 4 * along, across, along, self.qp, depth, strength);
            }
        }
    }

    /// All vertical edges in the 8 luma lines from `y` on. `data` begins `line`
    /// luma lines above.
    fn vertical<T: Pixel>(&self, data: &mut [T], y: usize, line: usize) {
        for x in (self.step..self.picture.width).step_by(self.step) {
            let strength = self.strength(x, y, true);
            if strength > self.sub as i32 {
                self.filter(data, (line >> self.sub) * self.stride + PAD + (x >> self.sub), 1, self.stride, strength);
            }
        }
    }

    /// The horizontal edge at luma line `y`, which is line `line` of `data`.
    fn horizontal<T: Pixel>(&self, data: &mut [T], y: usize, line: usize) {
        for x in (0..self.picture.width).step_by(8) {
            let strength = self.strength(x, y, false);
            if strength > self.sub as i32 {
                self.filter(data, line * self.stride + PAD + (x >> self.sub), self.stride, 1, strength);
            }
        }
    }
}

/// Four lines across a luma edge.
fn filter_luma<T: Pixel>(
    data: &mut [T],
    at: usize,
    across: usize,
    along: usize,
    qp: i32,
    depth: u32,
    strength: i32,
) {
    let tc = TC[(qp + 2 * (strength - 1)).clamp(0, 53) as usize] as i32 * (1 << (depth - 8));
    let beta = beta(qp.clamp(0, 51)) * (1 << (depth - 8));
    let sample = |v: i32| T::narrow(v.clamp(0, (1 << depth) - 1) as u16);
    let p = |data: &[T], line: usize, i: usize| data[at + line * along - (i + 1) * across].wide() as i32;
    let q = |data: &[T], line: usize, i: usize| data[at + line * along + i * across].wide() as i32;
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
            let near = |v: i32, old: i32| sample(v.clamp(old - 2 * tc, old + 2 * tc));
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
        data[start - across] = sample(ps[0] + delta);
        data[start] = sample(qs[0] - delta);
        let half = tc >> 1;
        if more_p {
            let d = ((((ps[2] + ps[0] + 1) >> 1) - ps[1] + delta) >> 1).clamp(-half, half);
            data[start - 2 * across] = sample(ps[1] + d);
        }
        if more_q {
            let d = ((((qs[2] + qs[0] + 1) >> 1) - qs[1] - delta) >> 1).clamp(-half, half);
            data[start + across] = sample(qs[1] + d);
        }
    }
}

fn filter_chroma<T: Pixel>(
    data: &mut [T],
    at: usize,
    across: usize,
    along: usize,
    lines: usize,
    qp_c: i32,
    depth: u32,
) {
    let tc = TC[(qp_c + 2).clamp(0, 53) as usize] as i32 * (1 << (depth - 8));
    let sample = |v: i32| T::narrow(v.clamp(0, (1 << depth) - 1) as u16);
    for line in 0..lines {
        let start = at + line * along;
        let v = |i: isize| data[(start as isize + i * across as isize) as usize].wide() as i32;
        let delta = ((((v(0) - v(-1)) << 2) + v(-2) - v(1) + 4) >> 3).clamp(-tc, tc);
        let (p, q) = (v(-1) + delta, v(0) - delta);
        data[start - across] = sample(p);
        data[start] = sample(q);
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

    fn encode(encoder: &mut VideoEncoder, yuv: &[u16]) -> EncodedFrame {
        match encoder.config.bit_depth {
            8 => encoder.encode(&yuv.iter().map(|&v| v as u8).collect::<Vec<_>>()),
            _ => encoder.encode_words(yuv),
        }
        .unwrap()
    }

    fn round_trip(w: usize, h: usize, bit_depth: u32, qp: i32, frames: usize, threads: usize) -> (usize, f64) {
        let config = VideoConfig {
            width: w,
            height: h,
            qp,
            keyframe_interval: 5,
            fps: 30.0,
            color: Some([1, 1, 1]),
            full_range: false,
            bit_depth,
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
            // The lowest bits of ten are different from sample to sample.
            let fine = |(i, v): (usize, u8)| (v as u16) << (bit_depth - 8) | (i % 3) as u16 & (1 << (bit_depth - 8)) - 1;
            let source: Vec<u16> = picture(w, h, t).into_iter().enumerate().map(fine).collect();
            if t == 3 {
                encoder.set_qp(qp + 6);
            }
            let frame = encode(&mut encoder, &source);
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
                    decoded.extend_from_slice(&plane.data[y * plane.width..][..w]);
                }
            }
            let wrong = decoded.iter().zip(made).position(|(a, b)| a != b);
            assert_eq!(wrong.map(|at| (at % w, at / w)), None, "{w}x{h} {bit_depth} bits qp {qp} picture {t}");
        }
        let mse = error / (w * h * 3 / 2 * frames) as f64;
        (size, 10.0 * (((1 << bit_depth) - 1) as f64).powi(2).log10() - 10.0 * mse.log10())
    }

    #[test]
    fn a_decoder_gets_what_the_encoder_has() {
        for (w, h) in [(64, 64), (16, 16), (18, 34), (32, 96), (200, 120), (322, 178)] {
            for qp in [4, 22, 30, 44] {
                round_trip(w, h, 8, qp, 7, 3);
                round_trip(w, h, 10, qp, 7, 3);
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
                let mut line = [0u16; 129];
                let sample = |x: usize, y: usize| picture.y.data[y * 128 + x];
                for i in 0..2 * n {
                    // Below this row of blocks nothing is there yet.
                    line[2 * n - 1 - i] = sample(x - 1, (y + i).min(63));
                    line[2 * n + 1 + i] = sample(x + i, y - 1);
                }
                line[2 * n] = sample(x - 1, y - 1);
                let line = if uses_smooth(mode, n) { smooth(&line, n) } else { line };
                let mut block = [0u16; 1024];
                predict_intra(&line, n, mode, true, 8, &mut block);
                let bytes = line.map(|v| v as u8);
                let mut same = [0u8; 1024];
                predict_intra(&bytes, n, mode, true, 8, &mut same);
                assert!(block.iter().zip(&same).all(|(&a, &b)| a == b as u16));
                oc_hevc::intra::predict(&mut picture, 0, x, y, n, mode, false, false, 5, 2);
                for i in 0..n * n {
                    let expected = picture.y.data[(y + i / n) * 128 + x + i % n];
                    assert_eq!(block[i], expected, "size {n} mode {mode} at {},{}", i % n, i / n);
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
            width: w, height: h, qp: 1, keyframe_interval: 3, fps: 30.0, color: None, full_range: false, bit_depth: 8, threads: 0,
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
            let wrong = picture.y.data.iter().zip(made).position(|(a, b)| a != b);
            assert_eq!(wrong.map(|at| (at % w, at / w)), None, "picture {t}");
        }
    }

    #[test]
    fn threads_do_not_change_the_result() {
        assert_eq!(round_trip(322, 178, 8, 27, 6, 1), round_trip(322, 178, 8, 27, 6, 8));
    }

    #[test]
    fn quality_follows_the_quantiser() {
        for depth in [8, 10] {
        let (large, good) = round_trip(320, 176, depth, 20, 6, 0);
        let (small, poor) = round_trip(320, 176, depth, 34, 6, 0);
        assert!(good > 40.0 && poor > 31.0 && good > poor + 5.0, "{good} {poor}");
        assert!(small * 5 < large * 2, "{small} {large}");
        }
    }

    #[test]
    fn sizes_and_quantisers_are_checked() {
        let config = |width, height, qp| VideoConfig {
            width, height, qp, keyframe_interval: 30, fps: 30.0, color: None, full_range: false, bit_depth: 8, threads: 1,
        };
        assert!(VideoEncoder::new(config(17, 32, 20)).is_err());
        assert!(VideoEncoder::new(config(8, 32, 20)).is_err());
        assert!(VideoEncoder::new(config(32, 32, 51)).is_err());
        assert!(VideoEncoder::new(config(32, 32, 20)).unwrap().encode(&[0; 100]).is_err());
    }
}
