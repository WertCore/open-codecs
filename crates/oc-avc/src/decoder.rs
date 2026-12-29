//! Slice header parsing (7.3.3), picture order count (8.2.1), the
//! decoded picture buffer with reference marking (8.2.5), reference
//! picture list initialisation and modification (8.2.4), and output
//! ordering. Macroblock decoding lives in [`crate::slice`].

use std::cmp::Reverse;
use std::collections::VecDeque;
use std::sync::{mpsc, Arc};
use std::thread;

use crate::bitreader::{ebsp_to_rbsp, BitReader};
use crate::error::{Error, Result};
use crate::mbinfo::MbInfo;
use crate::nal::{self, NalHeader};
use crate::param::{ParamSets, Pps, Sps};
use crate::picture::Picture;
use crate::shared::SharedPicture;
use crate::slice::{slice_qp, RefPic, SliceDecoder, SliceInfo};

/// One weighted-prediction entry for a reference index.
#[derive(Debug, Clone, Copy, Default)]
pub struct PredWeight {
    pub luma_flag: bool,
    pub luma_weight: i32,
    pub luma_offset: i32,
    pub chroma_flag: bool,
    pub chroma_weight: [i32; 2],
    pub chroma_offset: [i32; 2],
}

#[derive(Debug, Clone)]
pub struct RefListMod {
    pub idc: u32,
    pub abs_diff_pic_num_minus1: u32,
    pub long_term_pic_num: u32,
}

#[derive(Debug, Clone)]
pub struct MmcoOp {
    pub op: u32,
    pub diff_of_pic_nums_minus1: u32,
    pub long_term_pic_num: u32,
    pub long_term_frame_idx: u32,
    pub max_long_term_frame_idx_plus1: u32,
}

#[derive(Debug, Clone, Default)]
pub struct SliceHeader {
    pub first_mb_in_slice: u32,
    pub slice_type_raw: u32,
    /// slice_type modulo 5: 0 P, 1 B, 2 I, 3 SP, 4 SI.
    pub slice_type: u32,
    pub pps_id: u32,
    pub frame_num: u32,
    pub field_pic_flag: bool,
    pub bottom_field_flag: bool,
    pub idr_pic_id: u32,
    pub pic_order_cnt_lsb: u32,
    pub delta_pic_order_cnt_bottom: i32,
    pub delta_pic_order_cnt: [i32; 2],
    pub redundant_pic_cnt: u32,
    pub direct_spatial_mv_pred_flag: bool,
    pub num_ref_idx_active_override_flag: bool,
    pub num_ref_idx_l0_active_minus1: u32,
    pub num_ref_idx_l1_active_minus1: u32,
    pub ref_list_modification_flag_l0: bool,
    pub ref_list_modification_flag_l1: bool,
    pub ref_list_mod_l0: Vec<RefListMod>,
    pub ref_list_mod_l1: Vec<RefListMod>,
    pub luma_log2_weight_denom: u32,
    pub chroma_log2_weight_denom: u32,
    pub pred_weight_l0: Vec<PredWeight>,
    pub pred_weight_l1: Vec<PredWeight>,
    pub has_pred_weight_l0: bool,
    pub has_pred_weight_l1: bool,
    pub no_output_of_prior_pics_flag: bool,
    pub long_term_reference_flag: bool,
    pub adaptive_ref_pic_marking_mode_flag: bool,
    pub mmco: Vec<MmcoOp>,
    pub cabac_init_idc: u32,
    pub slice_qp_delta: i32,
    pub disable_deblocking_filter_idc: u32,
    pub slice_alpha_c0_offset_div2: i32,
    pub slice_beta_offset_div2: i32,
    /// Bit position in the RBSP where slice data begins.
    pub data_bit_pos: usize,
}

/// abs_diff_pic_num_minus1 (7.4.3.1) or difference_of_pic_nums_minus1
/// (7.4.3.3): differences between picture numbers of frames, so below
/// MaxPicNum = MaxFrameNum.
fn pic_num_diff_minus1(r: &mut BitReader, max_frame_num: u32) -> Result<u32> {
    match r.ue()? {
        v if v < max_frame_num => Ok(v),
        _ => Err(Error::Invalid("picture number difference out of range")),
    }
}

fn parse_ref_list_modification(
    r: &mut BitReader,
    max_frame_num: u32,
) -> Result<(bool, Vec<RefListMod>)> {
    let flag = r.flag()?;
    let mut mods = Vec::new();
    if flag {
        loop {
            let idc = r.ue()?;
            let mut m = RefListMod {
                idc,
                abs_diff_pic_num_minus1: 0,
                long_term_pic_num: 0,
            };
            match idc {
                3 => break,
                0 | 1 => m.abs_diff_pic_num_minus1 = pic_num_diff_minus1(r, max_frame_num)?,
                2 => m.long_term_pic_num = r.ue()?,
                _ => return Err(Error::Invalid("modification_of_pic_nums_idc > 3")),
            }
            mods.push(m);
            if mods.len() > 64 {
                return Err(Error::Invalid("too many reference list modifications"));
            }
        }
    }
    Ok((flag, mods))
}

/// pred_weight_table() (7.3.3.2). Unflagged entries carry the default
/// weight 2^denom and offset 0; signalled values are range-checked
/// (7.4.3.2) so crafted headers cannot overflow later arithmetic.
#[allow(clippy::type_complexity)]
fn parse_pred_weight_table(
    r: &mut BitReader,
    sps: &Sps,
    num_l0: usize,
    num_l1: usize,
    is_b: bool,
) -> Result<(u32, u32, Vec<PredWeight>, Vec<PredWeight>)> {
    let luma_denom = r.ue()?;
    let chroma_denom = if sps.chroma_format_idc != 0 {
        r.ue()?
    } else {
        0
    };
    if luma_denom > 7 || chroma_denom > 7 {
        return Err(Error::Invalid("log2_weight_denom > 7"));
    }
    let bounded = |v: i32| -> Result<i32> {
        if (-128..=127).contains(&v) {
            Ok(v)
        } else {
            Err(Error::Invalid("prediction weight or offset out of range"))
        }
    };
    let read_list = |r: &mut BitReader, n: usize| -> Result<Vec<PredWeight>> {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            let mut w = PredWeight {
                luma_weight: 1 << luma_denom,
                chroma_weight: [1 << chroma_denom; 2],
                ..Default::default()
            };
            w.luma_flag = r.flag()?;
            if w.luma_flag {
                w.luma_weight = bounded(r.se()?)?;
                w.luma_offset = bounded(r.se()?)?;
            }
            if sps.chroma_format_idc != 0 {
                w.chroma_flag = r.flag()?;
                if w.chroma_flag {
                    for c in 0..2 {
                        w.chroma_weight[c] = bounded(r.se()?)?;
                        w.chroma_offset[c] = bounded(r.se()?)?;
                    }
                }
            }
            v.push(w);
        }
        Ok(v)
    };
    let l0 = read_list(r, num_l0)?;
    let l1 = if is_b {
        read_list(r, num_l1)?
    } else {
        Vec::new()
    };
    Ok((luma_denom, chroma_denom, l0, l1))
}

pub fn parse_slice_header(
    nal: &[u8],
    header: NalHeader,
    params: &ParamSets,
) -> Result<(SliceHeader, Sps, Pps)> {
    if nal.len() < 2 {
        return Err(Error::Invalid("slice NAL too short"));
    }
    let rbsp = ebsp_to_rbsp(&nal[1..]);
    let mut r = BitReader::new(&rbsp);
    let first_mb = r.ue()?;
    let slice_type_raw = r.ue()?;
    if slice_type_raw > 9 {
        return Err(Error::Invalid("slice_type > 9"));
    }
    let pps_id = r.ue()?;
    let pps = params
        .pps
        .get(&pps_id)
        .cloned()
        .ok_or(Error::InvalidParameterSet("slice references unknown PPS"))?;
    let sps = params
        .sps
        .get(&pps.sps_id)
        .cloned()
        .ok_or(Error::InvalidParameterSet("PPS references unknown SPS"))?;
    if sps.separate_colour_plane_flag {
        return Err(Error::Unsupported("separate_colour_plane_flag"));
    }
    let slice_type = slice_type_raw % 5;
    if slice_type == 3 || slice_type == 4 {
        return Err(Error::Unsupported(if slice_type == 3 {
            "SP slices"
        } else {
            "SI slices"
        }));
    }
    let is_idr = header.nal_unit_type == nal::NAL_SLICE_IDR;
    let frame_num = r.u(sps.log2_max_frame_num_minus4 + 4)?;
    if !sps.frame_mbs_only_flag {
        if r.flag()? {
            return Err(Error::Unsupported("field pictures (field_pic_flag=1)"));
        }
        if sps.mb_adaptive_frame_field_flag {
            return Err(Error::Unsupported(
                "MBAFF frames (mb_adaptive_frame_field_flag=1)",
            ));
        }
    }
    let mut idr_pic_id = 0u32;
    if is_idr {
        idr_pic_id = r.ue()?;
    }
    let mut poc_lsb = 0u32;
    let mut delta_bottom = 0i32;
    let mut delta_poc = [0i32; 2];
    if sps.pic_order_cnt_type == 0 {
        poc_lsb = r.u(sps.log2_max_pic_order_cnt_lsb_minus4 + 4)?;
        if pps.bottom_field_pic_order_in_frame_present_flag {
            delta_bottom = r.se()?;
        }
    } else if sps.pic_order_cnt_type == 1 && !sps.delta_pic_order_always_zero_flag {
        delta_poc[0] = r.se()?;
        if pps.bottom_field_pic_order_in_frame_present_flag {
            delta_poc[1] = r.se()?;
        }
    }
    let mut redundant = 0u32;
    if pps.redundant_pic_cnt_present_flag {
        redundant = r.ue()?;
        if redundant != 0 {
            return Err(Error::Unsupported(
                "redundant pictures (redundant_pic_cnt != 0)",
            ));
        }
    }
    let is_b = slice_type == 1;
    let is_p = slice_type == 0;
    let direct_spatial = if is_b { r.flag()? } else { false };
    let mut num_override = false;
    let mut num_l0_minus1 = pps.num_ref_idx_l0_default_active_minus1;
    let mut num_l1_minus1 = pps.num_ref_idx_l1_default_active_minus1;
    if is_p || is_b {
        num_override = r.flag()?;
        if num_override {
            num_l0_minus1 = r.ue()?;
            if is_b {
                num_l1_minus1 = r.ue()?;
            }
        }
    }
    if num_l0_minus1 > 31 || num_l1_minus1 > 31 {
        return Err(Error::Invalid("num_ref_idx_active_minus1 > 31"));
    }
    let num_l0 = num_l0_minus1 as usize + 1;
    let num_l1 = num_l1_minus1 as usize + 1;
    let (mod0_flag, mod_l0) = if slice_type != 2 {
        parse_ref_list_modification(&mut r, sps.max_frame_num())?
    } else {
        (false, Vec::new())
    };
    let (mod1_flag, mod_l1) = if is_b {
        parse_ref_list_modification(&mut r, sps.max_frame_num())?
    } else {
        (false, Vec::new())
    };
    let mut luma_denom = 0u32;
    let mut chroma_denom = 0u32;
    let mut wl0: Vec<PredWeight> = Vec::new();
    let mut wl1: Vec<PredWeight> = Vec::new();
    let want = (pps.weighted_pred_flag && is_p) || (pps.weighted_bipred_idc == 1 && is_b);
    if want {
        let (ld, cd, a, b) = parse_pred_weight_table(&mut r, &sps, num_l0, num_l1, is_b)?;
        luma_denom = ld;
        chroma_denom = cd;
        wl0 = a;
        wl1 = b;
    }
    let mut no_output = false;
    let mut lt_ref = false;
    let mut adaptive = false;
    let mut mmco: Vec<MmcoOp> = Vec::new();
    if header.nal_ref_idc != 0 {
        if is_idr {
            no_output = r.flag()?;
            lt_ref = r.flag()?;
        } else {
            adaptive = r.flag()?;
            if adaptive {
                loop {
                    let op = r.ue()?;
                    if op == 0 {
                        break;
                    }
                    let mut m = MmcoOp {
                        op,
                        diff_of_pic_nums_minus1: 0,
                        long_term_pic_num: 0,
                        long_term_frame_idx: 0,
                        max_long_term_frame_idx_plus1: 0,
                    };
                    match op {
                        1 => {
                            m.diff_of_pic_nums_minus1 =
                                pic_num_diff_minus1(&mut r, sps.max_frame_num())?;
                        }
                        2 => m.long_term_pic_num = r.ue()?,
                        3 => {
                            m.diff_of_pic_nums_minus1 =
                                pic_num_diff_minus1(&mut r, sps.max_frame_num())?;
                            m.long_term_frame_idx = r.ue()?;
                        }
                        4 => {
                            m.max_long_term_frame_idx_plus1 = r.ue()?;
                            if m.max_long_term_frame_idx_plus1 > sps.max_num_ref_frames {
                                // 7.4.3.3
                                return Err(Error::Invalid(
                                    "max_long_term_frame_idx_plus1 > max_num_ref_frames",
                                ));
                            }
                        }
                        5 => {}
                        6 => m.long_term_frame_idx = r.ue()?,
                        _ => return Err(Error::Invalid("memory_management_control_operation > 6")),
                    }
                    mmco.push(m);
                    if mmco.len() > 66 {
                        return Err(Error::Invalid(
                            "too many memory_management_control_operations",
                        ));
                    }
                }
            }
        }
    }
    let mut cabac_init_idc = 0u32;
    if pps.entropy_coding_mode_flag && slice_type != 2 {
        cabac_init_idc = r.ue()?;
        if cabac_init_idc > 2 {
            return Err(Error::Invalid("cabac_init_idc > 2"));
        }
    }
    let slice_qp_delta = r.se()?;
    slice_qp(&pps, slice_qp_delta)?;
    let mut disable_deblock = 0u32;
    let mut alpha = 0i32;
    let mut beta = 0i32;
    if pps.deblocking_filter_control_present_flag {
        disable_deblock = r.ue()?;
        if disable_deblock > 2 {
            return Err(Error::Invalid("disable_deblocking_filter_idc > 2"));
        }
        if disable_deblock != 1 {
            alpha = r.se()?;
            beta = r.se()?;
            if !(-6..=6).contains(&alpha) || !(-6..=6).contains(&beta) {
                return Err(Error::Invalid("deblocking filter offset out of range"));
            }
        }
    }
    Ok((
        SliceHeader {
            first_mb_in_slice: first_mb,
            slice_type_raw,
            slice_type,
            pps_id,
            frame_num,
            field_pic_flag: false,
            bottom_field_flag: false,
            idr_pic_id,
            pic_order_cnt_lsb: poc_lsb,
            delta_pic_order_cnt_bottom: delta_bottom,
            delta_pic_order_cnt: delta_poc,
            redundant_pic_cnt: redundant,
            direct_spatial_mv_pred_flag: direct_spatial,
            num_ref_idx_active_override_flag: num_override,
            num_ref_idx_l0_active_minus1: num_l0_minus1,
            num_ref_idx_l1_active_minus1: num_l1_minus1,
            ref_list_modification_flag_l0: mod0_flag,
            ref_list_modification_flag_l1: mod1_flag,
            ref_list_mod_l0: mod_l0,
            ref_list_mod_l1: mod_l1,
            luma_log2_weight_denom: luma_denom,
            chroma_log2_weight_denom: chroma_denom,
            has_pred_weight_l0: !wl0.is_empty(),
            has_pred_weight_l1: !wl1.is_empty(),
            pred_weight_l0: wl0,
            pred_weight_l1: wl1,
            no_output_of_prior_pics_flag: no_output,
            long_term_reference_flag: lt_ref,
            adaptive_ref_pic_marking_mode_flag: adaptive,
            mmco,
            cabac_init_idc,
            slice_qp_delta,
            disable_deblocking_filter_idc: disable_deblock,
            slice_alpha_c0_offset_div2: alpha,
            slice_beta_offset_div2: beta,
            data_bit_pos: r.bit_pos(),
        },
        sps,
        pps,
    ))
}

/// One decoded picture buffer entry (frames only).
#[derive(Debug, Clone)]
pub struct DpbEntry {
    pub picture: Arc<SharedPicture>,
    pub frame_num: u32,
    pub poc: i32,
    pub short_term: bool,
    pub long_term: bool,
    pub long_term_frame_idx: u32,
}

impl DpbEntry {
    fn is_ref(&self) -> bool {
        self.short_term || self.long_term
    }
}

/// The picture currently being assembled from slices.
pub struct CurrentPicture {
    pub picture: Picture,
    pub sps: Sps,
    pub pps: Pps,
    pub frame_num: u32,
    pub frame_num_offset: i32,
    pub poc: i32,
    pub poc_msb: i32,
    pub top_poc: i32,
    pub is_idr: bool,
    pub nal_ref_idc: u8,
    pub mb_infos: Vec<MbInfo>,
    pub width_mbs: usize,
    pub height_mbs: usize,
    /// Deblocking parameters per slice number.
    pub slices: Vec<SliceInfo>,
    pub first_slice: SliceHeader,
    pub has_mmco5: bool,
    /// Output epoch (incremented at IDR / MMCO 5): display order is
    /// (epoch, POC), never a global POC sort.
    pub epoch: u32,
    /// A slice starting at macroblock 0 has been seen.
    pub seen_mb0: bool,
    /// Leading macroblock rows completely reconstructed / deblocked.
    pub rows_complete: usize,
    pub rows_deblocked: usize,
    /// With frame threading: where final rows are published for
    /// pictures that predict from this one.
    pub publish: Option<Arc<SharedPicture>>,
    /// With frame threading, on the parsing thread: the decoding
    /// thread's slice queue and the picture it fills.
    remote: Option<Remote>,
}

struct Remote {
    tx: mpsc::SyncSender<SliceJob>,
    shared: Arc<SharedPicture>,
}

/// One slice handed to a decoding thread.
struct SliceJob {
    sh: SliceHeader,
    sps: Sps,
    pps: Pps,
    slice_num: u32,
    refs: [Vec<RefPic>; 2],
    rbsp: Vec<u8>,
    info: SliceInfo,
}

impl CurrentPicture {
    fn row_complete(&self, r: usize) -> bool {
        let w = self.width_mbs;
        self.mb_infos[r * w..(r + 1) * w]
            .iter()
            .all(|m| m.decoded())
    }

    /// Called after each macroblock is reconstructed. Once a row and the
    /// row below it are complete, the row is deblocked (8.7): its
    /// samples are then final apart from the bottom 3 luma lines and the
    /// bottom chroma line, which the next row's top-edge filtering may
    /// still change. With frame threading those final lines are
    /// published to the pictures that predict from this one.
    pub fn mb_done(&mut self, addr: usize) {
        if (addr + 1) % self.width_mbs != 0 {
            return;
        }
        let done_before = self.rows_complete;
        while self.rows_complete < self.height_mbs && self.row_complete(self.rows_complete) {
            self.rows_complete += 1;
        }
        if self.rows_complete == done_before {
            return;
        }
        if let Some(s) = &self.publish {
            s.publish_infos(&self.mb_infos, self.rows_complete);
        }
        let start = self.rows_deblocked;
        let r = self.rows_complete.saturating_sub(1).max(start);
        if r > start {
            crate::deblock::deblock_rows(self, start..r);
            self.rows_deblocked = r;
            if let Some(s) = &self.publish {
                s.publish(&self.picture, 16 * r - 3, 8 * r - 1);
            }
        }
    }

    /// Deblock every row not yet deblocked.
    pub fn finish_rows(&mut self) {
        let h = self.height_mbs;
        if self.rows_deblocked < h {
            crate::deblock::deblock_rows(self, self.rows_deblocked..h);
            self.rows_deblocked = h;
        }
    }

    /// The header state, without sample or macroblock storage.
    fn header(&self) -> CurrentPicture {
        CurrentPicture {
            picture: Picture::new(0, 0, 0, 0, 8, 0),
            sps: self.sps.clone(),
            pps: self.pps.clone(),
            frame_num: self.frame_num,
            frame_num_offset: self.frame_num_offset,
            poc: self.poc,
            poc_msb: self.poc_msb,
            top_poc: self.top_poc,
            is_idr: self.is_idr,
            nal_ref_idc: self.nal_ref_idc,
            mb_infos: Vec::new(),
            width_mbs: self.width_mbs,
            height_mbs: self.height_mbs,
            slices: Vec::new(),
            first_slice: self.first_slice.clone(),
            has_mmco5: self.has_mmco5,
            epoch: self.epoch,
            seen_mb0: self.seen_mb0,
            rows_complete: 0,
            rows_deblocked: 0,
            publish: None,
            remote: None,
        }
    }
}

/// Decoding thread body: decode the picture's slices in order, then
/// deblock what is left and publish the finished picture. The first
/// error is kept and reported with the picture; a panic still releases
/// any thread waiting for rows of this picture.
fn run_worker(mut cur: CurrentPicture, rx: mpsc::Receiver<SliceJob>) {
    struct Release(Option<Arc<SharedPicture>>);
    impl Drop for Release {
        fn drop(&mut self) {
            if let Some(s) = self.0.take() {
                s.finish(
                    None,
                    Vec::new(),
                    Some(Error::Decode("decoding thread panicked".into())),
                );
            }
        }
    }
    let shared = cur
        .publish
        .clone()
        .expect("threaded picture has a shared buffer");
    let mut release = Release(Some(shared.clone()));
    let mut first_error = None;
    for job in rx {
        cur.slices.push(job.info);
        let result =
            SliceDecoder::new(&mut cur, &job.sh, job.sps, job.pps, job.slice_num, job.refs)
                .and_then(|mut d| d.decode(&job.rbsp, job.sh.data_bit_pos));
        if let Err(e) = result {
            first_error.get_or_insert(e);
        }
    }
    cur.finish_rows();
    let infos = std::mem::take(&mut cur.mb_infos);
    release.0 = None;
    shared.finish(Some(&cur.picture), infos, first_error);
}

pub struct Decoder {
    pub params: ParamSets,
    dpb: Vec<DpbEntry>,
    /// Pictures waiting for output: (epoch, POC, picture).
    output: Vec<(u32, i32, Arc<SharedPicture>)>,
    /// Decoding threads (1 = decode on the calling thread).
    threads: usize,
    jobs: VecDeque<thread::JoinHandle<()>>,
    epoch_counter: u32,
    current: Option<CurrentPicture>,
    next_pic_id: i32,
    // POC state.
    prev_ref_poc_msb: i32,
    prev_ref_poc_lsb: i32,
    prev_frame_num: u32,
    prev_frame_num_offset: i32,
    /// PrevRefFrameNum (7.4.3): frame_num of the last reference picture,
    /// or of the last frame inferred for a frame_num gap.
    prev_ref_frame_num: u32,
    max_long_term_frame_idx: Option<u32>,
    reorder_depth: usize,
    debug: bool,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // Close the open picture's slice queue, then let every decoding
        // thread finish before the decoder goes away.
        self.current = None;
        while let Some(j) = self.jobs.pop_front() {
            let _ = j.join();
        }
    }
}

impl Decoder {
    pub fn new() -> Decoder {
        Decoder {
            params: ParamSets::default(),
            dpb: Vec::new(),
            output: Vec::new(),
            threads: 1,
            jobs: VecDeque::new(),
            epoch_counter: 0,
            current: None,
            next_pic_id: 0,
            prev_ref_poc_msb: 0,
            prev_ref_poc_lsb: 0,
            prev_frame_num: 0,
            prev_frame_num_offset: 0,
            prev_ref_frame_num: 0,
            max_long_term_frame_idx: None,
            reorder_depth: 16,
            debug: std::env::var_os("OC_AVC_DEBUG").is_some(),
        }
    }

    /// A decoder that decodes up to `threads` pictures at once (frame
    /// threading). Parsing, reference marking and output order stay on
    /// the calling thread; each picture's slice data, reconstruction and
    /// deblocking run on their own thread, and a picture predicts from a
    /// reference as soon as the rows it needs are final. The output is
    /// identical to single-threaded decoding.
    pub fn with_threads(threads: usize) -> Decoder {
        let mut d = Decoder::new();
        d.threads = threads.max(1);
        d
    }

    /// Feed one NAL unit (without start code). Returns a picture that is
    /// due for display, if any; the rest come from [`Decoder::flush`].
    pub fn decode_nal(&mut self, nal: &[u8]) -> Result<Option<Picture>> {
        let header = NalHeader::parse(nal)?;
        match header.nal_unit_type {
            nal::NAL_SPS => {
                let sps = Sps::parse_nal(nal)?;
                self.params.sps.insert(sps.sps_id, sps);
                Ok(None)
            }
            nal::NAL_PPS => {
                let pps = Pps::parse_with(nal, Some(&self.params.sps))?;
                self.params.pps.insert(pps.pps_id, pps);
                Ok(None)
            }
            nal::NAL_AUD | nal::NAL_SEI | nal::NAL_SPS_EXT | 10 | 11 | 12 => {
                if header.nal_unit_type == nal::NAL_AUD
                    || header.nal_unit_type == 10
                    || header.nal_unit_type == 11
                {
                    // Access unit boundary: complete the pending picture.
                    return self.finish_current_picture();
                }
                Ok(None)
            }
            nal::NAL_SLICE | nal::NAL_SLICE_IDR => self.decode_slice(nal, header),
            2..=4 => Err(Error::Unsupported(
                "slice data partitioning (Extended profile)",
            )),
            14 | 15 | 20 => Err(Error::Unsupported("SVC/MVC NAL units")),
            _ => Ok(None),
        }
    }

    fn decode_slice(&mut self, nal: &[u8], header: NalHeader) -> Result<Option<Picture>> {
        let (sh, sps, pps) = parse_slice_header(nal, header, &self.params)?;
        if self.debug {
            eprintln!(
                "slice type={} first_mb={} frame_num={} poc_lsb={} ref={} idr={} qp_delta={} cabac={}",
                sh.slice_type, sh.first_mb_in_slice, sh.frame_num, sh.pic_order_cnt_lsb, header.nal_ref_idc, header.nal_unit_type == 5, sh.slice_qp_delta, pps.entropy_coding_mode_flag
            );
        }
        if sps.chroma_format_idc > 1 {
            return Err(Error::Unsupported(match sps.chroma_format_idc {
                2 => "chroma_format_idc=2 (4:2:2)",
                _ => "chroma_format_idc=3 (4:4:4)",
            }));
        }
        if sps.bit_depth_luma != 8 || sps.bit_depth_chroma != 8 {
            return Err(Error::Unsupported("bit depth != 8"));
        }
        if sps.qpprime_y_zero_transform_bypass_flag {
            return Err(Error::Unsupported(
                "qpprime_y_zero_transform_bypass (lossless transform bypass)",
            ));
        }
        if pps.num_slice_groups_minus1 > 0 {
            return Err(Error::Unsupported(
                "FMO slice groups (num_slice_groups_minus1 > 0)",
            ));
        }
        let is_idr = header.nal_unit_type == nal::NAL_SLICE_IDR;
        let new_picture = match &self.current {
            None => true,
            Some(cur) => {
                cur.frame_num != sh.frame_num
                    || cur.pps.pps_id != sh.pps_id
                    || cur.is_idr != is_idr
                    || (cur.nal_ref_idc == 0) != (header.nal_ref_idc == 0)
                    || (is_idr && cur.first_slice.idr_pic_id != sh.idr_pic_id)
                    || cur.first_slice.pic_order_cnt_lsb != sh.pic_order_cnt_lsb
                    || cur.first_slice.delta_pic_order_cnt_bottom != sh.delta_pic_order_cnt_bottom
                    || cur.first_slice.delta_pic_order_cnt != sh.delta_pic_order_cnt
                    || sh.first_mb_in_slice == 0 && cur.seen_mb0
            }
        };
        let mut emitted = None;
        if new_picture {
            emitted = self.finish_current_picture()?;
            self.start_picture(
                sh.clone(),
                sps.clone(),
                pps.clone(),
                is_idr,
                header.nal_ref_idc,
            )?;
        }
        let cur = self.current.as_mut().expect("current picture");
        // Every slice of a picture must describe the same frame geometry;
        // a parameter set re-sent with different content mid-picture is
        // rejected rather than decoded against mismatched buffers.
        if sps.width() != cur.sps.width()
            || sps.height() != cur.sps.height()
            || sps.chroma_format_idc != cur.sps.chroma_format_idc
        {
            return Err(Error::Invalid(
                "slice SPS geometry differs from the current picture",
            ));
        }
        let info = SliceInfo {
            disable_deblocking_filter_idc: sh.disable_deblocking_filter_idc,
            filter_offset_a: sh.slice_alpha_c0_offset_div2 * 2,
            filter_offset_b: sh.slice_beta_offset_div2 * 2,
        };
        cur.seen_mb0 |= sh.first_mb_in_slice == 0;
        let refs = self.build_ref_lists(&sh)?;
        let rbsp = ebsp_to_rbsp(&nal[1..]);
        let cur = self.current.as_mut().expect("current picture");
        if cur.slices.len() >= cur.width_mbs * cur.height_mbs {
            // Every slice holds at least one macroblock.
            return Err(Error::Invalid("more slices than macroblocks in a picture"));
        }
        if let Some(remote) = &cur.remote {
            let slice_num = cur.slices.len() as u32;
            cur.slices.push(info);
            let job = SliceJob {
                sh,
                sps,
                pps,
                slice_num,
                refs,
                rbsp,
                info,
            };
            // A send fails only if the decoding thread is gone; its
            // outcome is reported with the picture.
            let _ = remote.tx.send(job);
            return Ok(emitted);
        }
        let slice_num = cur.slices.len() as u32;
        cur.slices.push(info);
        let mut dec = SliceDecoder::new(cur, &sh, sps, pps, slice_num, refs)?;
        dec.decode(&rbsp, sh.data_bit_pos)?;
        Ok(emitted)
    }

    fn compute_poc(
        &self,
        sps: &Sps,
        sh: &SliceHeader,
        is_idr: bool,
        nal_ref_idc: u8,
    ) -> (i32, i32, i32, i32) {
        // Returns (POC, PicOrderCntMsb, TopFieldOrderCnt, FrameNumOffset).
        let max_frame_num = sps.max_frame_num() as i32;
        let frame_num_offset = if is_idr {
            0
        } else if self.prev_frame_num > sh.frame_num {
            self.prev_frame_num_offset + max_frame_num
        } else {
            self.prev_frame_num_offset
        };
        match sps.pic_order_cnt_type {
            0 => {
                let max_lsb = sps.max_poc_lsb() as i32;
                let (prev_msb, prev_lsb) = if is_idr {
                    (0, 0)
                } else {
                    (self.prev_ref_poc_msb, self.prev_ref_poc_lsb)
                };
                let lsb = sh.pic_order_cnt_lsb as i32;
                let msb = if lsb < prev_lsb && prev_lsb - lsb >= max_lsb / 2 {
                    prev_msb + max_lsb
                } else if lsb > prev_lsb && lsb - prev_lsb > max_lsb / 2 {
                    prev_msb - max_lsb
                } else {
                    prev_msb
                };
                let top = msb + lsb;
                let bottom = top + sh.delta_pic_order_cnt_bottom;
                (top.min(bottom), msb, top, frame_num_offset)
            }
            1 => {
                let n = sps.num_ref_frames_in_pic_order_cnt_cycle as i32;
                let mut abs = if n != 0 {
                    frame_num_offset + sh.frame_num as i32
                } else {
                    0
                };
                if nal_ref_idc == 0 && abs > 0 {
                    abs -= 1;
                }
                let mut expected = 0i32;
                if abs > 0 {
                    let delta_cycle: i32 = sps.offset_for_ref_frame.iter().sum();
                    let cycle = (abs - 1) / n;
                    let in_cycle = (abs - 1) % n;
                    expected = cycle.wrapping_mul(delta_cycle);
                    for i in 0..=in_cycle as usize {
                        expected =
                            expected.wrapping_add(*sps.offset_for_ref_frame.get(i).unwrap_or(&0));
                    }
                }
                if nal_ref_idc == 0 {
                    expected = expected.wrapping_add(sps.offset_for_non_ref_pic);
                }
                let top = expected.wrapping_add(sh.delta_pic_order_cnt[0]);
                let bottom = top
                    .wrapping_add(sps.offset_for_top_to_bottom_field)
                    .wrapping_add(sh.delta_pic_order_cnt[1]);
                (top.min(bottom), 0, top, frame_num_offset)
            }
            _ => {
                let poc = if is_idr {
                    0
                } else if nal_ref_idc == 0 {
                    2 * (frame_num_offset + sh.frame_num as i32) - 1
                } else {
                    2 * (frame_num_offset + sh.frame_num as i32)
                };
                (poc, 0, poc, frame_num_offset)
            }
        }
    }

    fn start_picture(
        &mut self,
        sh: SliceHeader,
        sps: Sps,
        pps: Pps,
        is_idr: bool,
        nal_ref_idc: u8,
    ) -> Result<()> {
        if is_idr {
            // IDR: every reference picture becomes unused (8.2.5.1); the
            // pictures still waiting for output belong to the previous epoch.
            self.dpb.clear();
            self.max_long_term_frame_idx = None;
        } else {
            self.fill_frame_num_gap(&sps, sh.frame_num);
        }
        let (poc, msb, top, frame_num_offset) = self.compute_poc(&sps, &sh, is_idr, nal_ref_idc);
        let (vw, vh) = sps.visible_size();
        let mut picture = Picture::new(
            sps.width(),
            sps.height(),
            vw,
            vh,
            sps.bit_depth_luma,
            sps.chroma_format_idc,
        );
        picture.poc = poc;
        picture.crop_left = sps.crop_left();
        picture.crop_top = sps.crop_top();
        picture.id = self.next_pic_id;
        self.next_pic_id = self.next_pic_id.wrapping_add(1) & 0x3fff_ffff;
        let width_mbs = sps.width_mbs();
        let height_mbs = sps.frame_height_mbs();
        let has_mmco5 = sh.mmco.iter().any(|m| m.op == 5);
        if is_idr || has_mmco5 {
            self.epoch_counter += 1;
        }
        self.reorder_depth = sps.reorder_depth();
        self.current = Some(CurrentPicture {
            picture,
            sps,
            pps,
            frame_num: sh.frame_num,
            frame_num_offset,
            poc,
            poc_msb: msb,
            top_poc: top,
            is_idr,
            nal_ref_idc,
            mb_infos: vec![MbInfo::default(); width_mbs * height_mbs],
            width_mbs,
            height_mbs,
            slices: Vec::new(),
            first_slice: sh,
            has_mmco5,
            epoch: self.epoch_counter,
            seen_mb0: false,
            rows_complete: 0,
            rows_deblocked: 0,
            publish: None,
            remote: None,
        });
        if self.threads > 1 {
            // Bound the pictures in flight: the oldest decoding thread
            // depends only on pictures older still, so joining it always
            // completes.
            while self.jobs.len() >= self.threads {
                if let Some(j) = self.jobs.pop_front() {
                    let _ = j.join();
                }
            }
            let mut cur = self.current.take().expect("current picture");
            let shared = Arc::new(SharedPicture::pending(&cur.picture));
            cur.publish = Some(shared.clone());
            let mut header = cur.header();
            // A short bounded queue: when the decoding thread falls behind,
            // parsing waits instead of buffering slices without limit.
            let (tx, rx) = mpsc::sync_channel(4);
            header.remote = Some(Remote { tx, shared });
            self.jobs
                .push_back(thread::spawn(move || run_worker(cur, rx)));
            self.current = Some(header);
        }
        Ok(())
    }

    fn pic_num(&self, e: &DpbEntry, cur_frame_num: u32, max_frame_num: u32) -> i32 {
        if e.frame_num > cur_frame_num {
            e.frame_num as i32 - max_frame_num as i32
        } else {
            e.frame_num as i32
        }
    }

    /// Reference picture lists for a slice (8.2.4).
    fn build_ref_lists(&self, sh: &SliceHeader) -> Result<[Vec<RefPic>; 2]> {
        let cur = self.current.as_ref().expect("current picture");
        if sh.slice_type == 2 {
            return Ok([Vec::new(), Vec::new()]);
        }
        let max_frame_num = cur.sps.max_frame_num();
        let short: Vec<&DpbEntry> = self.dpb.iter().filter(|e| e.short_term).collect();
        let mut long: Vec<&DpbEntry> = self.dpb.iter().filter(|e| e.long_term).collect();
        long.sort_by_key(|e| e.long_term_frame_idx);
        let mut lists: [Vec<&DpbEntry>; 2] = [Vec::new(), Vec::new()];
        if sh.slice_type == 0 {
            let mut s = short.clone();
            s.sort_by_key(|e| -self.pic_num(e, cur.frame_num, max_frame_num));
            lists[0] = s.into_iter().chain(long.iter().copied()).collect();
        } else {
            let mut before: Vec<&DpbEntry> =
                short.iter().copied().filter(|e| e.poc < cur.poc).collect();
            let mut after: Vec<&DpbEntry> =
                short.iter().copied().filter(|e| e.poc > cur.poc).collect();
            before.sort_by_key(|e| Reverse(e.poc));
            after.sort_by_key(|e| e.poc);
            lists[0] = before
                .iter()
                .chain(after.iter())
                .copied()
                .chain(long.iter().copied())
                .collect();
            lists[1] = after
                .iter()
                .chain(before.iter())
                .copied()
                .chain(long.iter().copied())
                .collect();
            if lists[1].len() > 1
                && lists[0]
                    .iter()
                    .zip(lists[1].iter())
                    .all(|(a, b)| Arc::ptr_eq(&a.picture, &b.picture))
                && lists[0].len() == lists[1].len()
            {
                lists[1].swap(0, 1);
            }
        }
        let nums = [
            sh.num_ref_idx_l0_active_minus1 as usize + 1,
            sh.num_ref_idx_l1_active_minus1 as usize + 1,
        ];
        let mods = [&sh.ref_list_mod_l0, &sh.ref_list_mod_l1];
        let mut out: [Vec<RefPic>; 2] = [Vec::new(), Vec::new()];
        let curr_pic_num = cur.frame_num as i32;
        for list in 0..if sh.slice_type == 1 { 2 } else { 1 } {
            let n = nums[list];
            let mut l: Vec<Option<&DpbEntry>> = lists[list].iter().copied().map(Some).collect();
            l.truncate(n);
            l.resize(n + 1, None);
            let mut pred = curr_pic_num;
            let mut ref_idx = 0usize;
            for m in mods[list].iter() {
                let target: Option<&DpbEntry>;
                let is_target: Box<dyn Fn(&DpbEntry) -> bool>;
                match m.idc {
                    0 | 1 => {
                        let d = m.abs_diff_pic_num_minus1 as i32 + 1;
                        let max = max_frame_num as i32;
                        let no_wrap = if m.idc == 0 {
                            if pred - d < 0 {
                                pred - d + max
                            } else {
                                pred - d
                            }
                        } else if pred + d >= max {
                            pred + d - max
                        } else {
                            pred + d
                        };
                        pred = no_wrap;
                        let pn = if no_wrap > curr_pic_num {
                            no_wrap - max
                        } else {
                            no_wrap
                        };
                        target = short
                            .iter()
                            .copied()
                            .find(|e| self.pic_num(e, cur.frame_num, max_frame_num) == pn);
                        let fnum = cur.frame_num;
                        is_target = Box::new(move |e: &DpbEntry| {
                            e.short_term && {
                                let p = if e.frame_num > fnum {
                                    e.frame_num as i32 - max
                                } else {
                                    e.frame_num as i32
                                };
                                p == pn
                            }
                        });
                    }
                    2 => {
                        let lt = m.long_term_pic_num;
                        target = long.iter().copied().find(|e| e.long_term_frame_idx == lt);
                        is_target = Box::new(move |e: &DpbEntry| {
                            e.long_term && e.long_term_frame_idx == lt
                        });
                    }
                    _ => continue,
                }
                let Some(t) = target else {
                    return Err(Error::Invalid(
                        "reference list modification names a missing picture",
                    ));
                };
                if ref_idx > n {
                    break;
                }
                for c in (ref_idx + 1..=n).rev() {
                    l[c] = l[c - 1];
                }
                l[ref_idx] = Some(t);
                ref_idx += 1;
                let mut nidx = ref_idx;
                for c in ref_idx..=n {
                    if let Some(e) = l[c] {
                        if !is_target(e) {
                            l[nidx] = Some(e);
                            nidx += 1;
                        }
                    } else {
                        l[nidx] = None;
                        nidx += 1;
                    }
                }
                for item in l.iter_mut().take(n + 1).skip(nidx) {
                    *item = None;
                }
            }
            l.truncate(n);
            for e in l.into_iter() {
                match e {
                    Some(e) => {
                        let p = &e.picture;
                        if p.width != cur.sps.width()
                            || p.height != cur.sps.height()
                            || p.chroma_format_idc != cur.sps.chroma_format_idc
                        {
                            return Err(Error::Invalid(
                                "reference picture geometry differs from the current picture",
                            ));
                        }
                        out[list].push(RefPic {
                            pic: e.picture.clone(),
                            poc: e.poc,
                            long_term: e.long_term,
                        })
                    }
                    None => break,
                }
            }
        }
        Ok(out)
    }

    fn finish_current_picture(&mut self) -> Result<Option<Picture>> {
        let mut cur = match self.current.take() {
            Some(c) => c,
            None => return Ok(None),
        };
        let is_ref = cur.nal_ref_idc != 0;
        let mut poc = cur.poc;
        if cur.has_mmco5 {
            // 8.2.1: after MMCO 5 the picture's order counts are rebased.
            poc -= cur.poc;
        }
        let rc = match cur.remote.take() {
            // Dropping the sender ends the decoding thread's slice queue;
            // it finishes the picture on its own.
            Some(remote) => remote.shared,
            None => {
                cur.finish_rows();
                let mut picture =
                    std::mem::replace(&mut cur.picture, Picture::new(0, 0, 0, 0, 8, 0));
                picture.mb_infos = std::mem::take(&mut cur.mb_infos);
                picture.poc = poc;
                Arc::new(SharedPicture::complete(picture))
            }
        };
        // POC / frame_num state for the next pictures (8.2.1).
        self.prev_frame_num = if cur.has_mmco5 { 0 } else { cur.frame_num };
        self.prev_frame_num_offset = if cur.has_mmco5 {
            0
        } else {
            cur.frame_num_offset
        };
        if is_ref {
            self.prev_ref_frame_num = if cur.has_mmco5 { 0 } else { cur.frame_num };
            if cur.has_mmco5 {
                self.prev_ref_poc_msb = 0;
                self.prev_ref_poc_lsb = cur.top_poc - cur.poc;
            } else {
                self.prev_ref_poc_msb = cur.poc_msb;
                self.prev_ref_poc_lsb = cur.first_slice.pic_order_cnt_lsb as i32;
            }
            self.mark_references(&cur, rc.clone(), poc);
        }
        self.output.push((cur.epoch, poc, rc));
        self.bump(false)
    }

    /// Reference picture marking (8.2.5) for the just-decoded picture.
    fn mark_references(&mut self, cur: &CurrentPicture, pic: Arc<SharedPicture>, poc: i32) {
        let max_frame_num = cur.sps.max_frame_num();
        let mut entry = DpbEntry {
            picture: pic,
            frame_num: if cur.has_mmco5 { 0 } else { cur.frame_num },
            poc,
            short_term: true,
            long_term: false,
            long_term_frame_idx: 0,
        };
        if cur.is_idr {
            if cur.first_slice.long_term_reference_flag {
                entry.short_term = false;
                entry.long_term = true;
                self.max_long_term_frame_idx = Some(0);
            } else {
                self.max_long_term_frame_idx = None;
            }
            self.dpb.push(entry);
            return;
        }
        if cur.first_slice.adaptive_ref_pic_marking_mode_flag {
            let curr_pic_num = cur.frame_num as i32;
            for op in &cur.first_slice.mmco {
                match op.op {
                    1 | 3 => {
                        let pn = curr_pic_num - (op.diff_of_pic_nums_minus1 as i32 + 1);
                        let fnum = cur.frame_num;
                        if op.op == 3 {
                            for e in self.dpb.iter_mut() {
                                if e.long_term && e.long_term_frame_idx == op.long_term_frame_idx {
                                    e.long_term = false;
                                }
                            }
                        }
                        for e in self.dpb.iter_mut() {
                            let p = if e.frame_num > fnum {
                                e.frame_num as i32 - max_frame_num as i32
                            } else {
                                e.frame_num as i32
                            };
                            if e.short_term && p == pn {
                                e.short_term = false;
                                if op.op == 3 {
                                    e.long_term = true;
                                    e.long_term_frame_idx = op.long_term_frame_idx;
                                }
                            }
                        }
                    }
                    2 => {
                        for e in self.dpb.iter_mut() {
                            if e.long_term && e.long_term_frame_idx == op.long_term_pic_num {
                                e.long_term = false;
                            }
                        }
                    }
                    4 => {
                        self.max_long_term_frame_idx = if op.max_long_term_frame_idx_plus1 == 0 {
                            None
                        } else {
                            Some(op.max_long_term_frame_idx_plus1 - 1)
                        };
                        for e in self.dpb.iter_mut() {
                            if e.long_term
                                && self
                                    .max_long_term_frame_idx
                                    .map(|m| e.long_term_frame_idx > m)
                                    .unwrap_or(true)
                            {
                                e.long_term = false;
                            }
                        }
                    }
                    5 => {
                        for e in self.dpb.iter_mut() {
                            e.short_term = false;
                            e.long_term = false;
                        }
                        self.max_long_term_frame_idx = None;
                    }
                    6 => {
                        for e in self.dpb.iter_mut() {
                            if e.long_term && e.long_term_frame_idx == op.long_term_frame_idx {
                                e.long_term = false;
                            }
                        }
                        entry.short_term = false;
                        entry.long_term = true;
                        entry.long_term_frame_idx = op.long_term_frame_idx;
                    }
                    _ => {}
                }
            }
        }
        // Sliding window (8.2.5.3) when no adaptive marking was sent. A
        // conforming stream never overflows after adaptive marking
        // either; for damaged streams the same eviction (falling back to
        // the lowest long-term index) keeps the DPB within
        // max_num_ref_frames instead of growing without bound.
        self.sliding_window(cur.sps.max_num_ref_frames, max_frame_num, cur.frame_num);
        self.dpb.retain(|e| e.is_ref());
        self.dpb.push(entry);
    }

    /// Make room for one more reference frame (8.2.5.3): evict the
    /// short-term frame with the smallest FrameNumWrap. A conforming
    /// stream never needs more; for damaged streams the lowest long-term
    /// index goes next so the DPB stays within max_num_ref_frames.
    fn sliding_window(&mut self, max_num_ref_frames: u32, max_frame_num: u32, fnum: u32) {
        let max_refs = max_num_ref_frames.max(1) as usize;
        while self.dpb.iter().filter(|e| e.is_ref()).count() >= max_refs {
            let oldest = self
                .dpb
                .iter()
                .enumerate()
                .filter(|(_, e)| e.short_term)
                .min_by_key(|(_, e)| {
                    if e.frame_num > fnum {
                        e.frame_num as i32 - max_frame_num as i32
                    } else {
                        e.frame_num as i32
                    }
                })
                .map(|(i, _)| i);
            match oldest {
                Some(i) => self.dpb[i].short_term = false,
                None => match self
                    .dpb
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| e.long_term)
                    .min_by_key(|(_, e)| e.long_term_frame_idx)
                    .map(|(i, _)| i)
                {
                    Some(i) => self.dpb[i].long_term = false,
                    None => break,
                },
            }
        }
        self.dpb.retain(|e| e.is_ref());
    }

    /// Gaps in frame_num (8.2.5.2): every skipped frame_num value is
    /// inferred as a "non-existing" short-term frame and goes through the
    /// sliding window, so later sliding-window evictions and PicNum-based
    /// list modifications and MMCOs address the same frames as the
    /// encoder's. Non-existing frames are never output; a conforming
    /// stream never predicts from them, so their samples are only a
    /// placeholder. Streams that do not allow gaps get the same
    /// treatment as the recovery from a lost frame.
    fn fill_frame_num_gap(&mut self, sps: &Sps, frame_num: u32) {
        let max = sps.max_frame_num();
        let prev = self.prev_ref_frame_num;
        if frame_num == prev || frame_num == (prev + 1) % max {
            return;
        }
        let gap = (frame_num + max - prev - 1) % max;
        // Only the last max_num_ref_frames inferred frames can survive
        // the sliding window, so only those get placeholder samples.
        let keep = sps.max_num_ref_frames.max(1);
        let (vw, vh) = sps.visible_size();
        let mut placeholder: Option<Arc<SharedPicture>> = None;
        for k in 0..gap {
            let unused = (prev + 1 + k) % max;
            let frame_num_offset = if self.prev_frame_num > unused {
                self.prev_frame_num_offset + max as i32
            } else {
                self.prev_frame_num_offset
            };
            self.sliding_window(sps.max_num_ref_frames, max, unused);
            let picture = if gap - k <= keep {
                let mut p = Picture::new(
                    sps.width(),
                    sps.height(),
                    vw,
                    vh,
                    sps.bit_depth_luma,
                    sps.chroma_format_idc,
                );
                p.id = self.next_pic_id;
                self.next_pic_id = self.next_pic_id.wrapping_add(1) & 0x3fff_ffff;
                Arc::new(SharedPicture::complete(p))
            } else {
                placeholder
                    .get_or_insert_with(|| {
                        Arc::new(SharedPicture::complete(Picture::new(0, 0, 0, 0, 8, 0)))
                    })
                    .clone()
            };
            // POC of an inferred frame only orders it in B-slice list
            // initialisation; type 1/2 derive it from frame_num (8.2.1).
            let poc = match sps.pic_order_cnt_type {
                2 => 2 * (frame_num_offset + unused as i32),
                _ => self.dpb.iter().map(|e| e.poc).max().unwrap_or(0),
            };
            self.dpb.push(DpbEntry {
                picture,
                frame_num: unused,
                poc,
                short_term: true,
                long_term: false,
                long_term_frame_idx: 0,
            });
            self.prev_frame_num = unused;
            self.prev_frame_num_offset = frame_num_offset;
            self.prev_ref_frame_num = unused;
        }
    }

    /// Emit the next picture in output order once more pictures are
    /// buffered than the stream may reorder (or all of them on flush).
    /// With frame threading this waits for that picture to finish; if
    /// decoding it failed, the error is returned instead of the picture.
    fn bump(&mut self, all: bool) -> Result<Option<Picture>> {
        // With frame threading the newest pictures are usually still
        // decoding; holding up to `threads` more pictures before output
        // keeps the parsing thread from waiting on them. Output order is
        // unchanged: once `reorder_depth` pictures are buffered, no later
        // picture can precede the earliest of them (C.4.5.3).
        let depth = self.reorder_depth + self.threads - 1;
        if self.output.is_empty() || (!all && self.output.len() <= depth) {
            return Ok(None);
        }
        let Some((idx, _)) = self
            .output
            .iter()
            .enumerate()
            .min_by_key(|(_, (epoch, poc, _))| (*epoch, *poc))
        else {
            return Ok(None);
        };
        self.output[idx].2.wait_done();
        let (_, poc, p) = self.output.remove(idx);
        if let Some(e) = p.take_error() {
            // The damaged picture is dropped, so every picture pushed is
            // removed exactly once and the queue stays bounded.
            return Err(e);
        }
        let mut pic = match Arc::try_unwrap(p) {
            Ok(shared) => shared.into_picture(),
            Err(shared) => shared.picture().clone(),
        };
        pic.poc = poc;
        pic.mb_infos = Vec::new();
        Ok(Some(pic))
    }

    /// Every picture still buffered for reordering, in display order.
    /// Decoding errors are not reported here; pictures that met one are
    /// still emitted.
    pub fn flush(&mut self) -> Vec<Picture> {
        let mut out = Vec::new();
        loop {
            match self.finish_current_picture() {
                Ok(Some(pic)) => out.push(pic),
                Ok(None) => break,
                Err(_) => continue,
            }
        }
        loop {
            match self.bump(true) {
                Ok(Some(p)) => out.push(p),
                Ok(None) => break,
                Err(_) => continue,
            }
        }
        while let Some(j) = self.jobs.pop_front() {
            let _ = j.join();
        }
        out
    }

    pub fn current_mut(&mut self) -> Option<&mut CurrentPicture> {
        self.current.as_mut()
    }
    pub fn current(&self) -> Option<&CurrentPicture> {
        self.current.as_ref()
    }
    pub fn params(&self) -> &ParamSets {
        &self.params
    }
    pub fn debug(&self) -> bool {
        self.debug
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crafted_weight_out_of_range_is_rejected() {
        // luma_log2_weight_denom 0, chroma 0, one entry with luma flag and
        // weight 200 (se 200 -> codeNum 399).
        let mut bits = String::new();
        let ue = |v: u32, s: &mut String| {
            let code = v + 1;
            let len = 32 - code.leading_zeros();
            for _ in 0..len - 1 {
                s.push('0');
            }
            for i in (0..len).rev() {
                s.push(if code >> i & 1 == 1 { '1' } else { '0' });
            }
        };
        ue(0, &mut bits);
        ue(0, &mut bits);
        bits.push('1');
        ue(399, &mut bits);
        ue(0, &mut bits);
        bits.push('0');
        let mut bytes = vec![0u8; bits.len().div_ceil(8) + 2];
        for (i, c) in bits.bytes().enumerate() {
            if c == b'1' {
                bytes[i / 8] |= 0x80 >> (i % 8);
            }
        }
        let sps = Sps::parse_nal(&[
            0x67, 0x42, 0xc0, 0x0a, 0xd9, 0x1e, 0x84, 0x00, 0x00, 0x03, 0x00, 0x04, 0x00, 0x00,
            0x03, 0x00, 0x28, 0x3c, 0x48, 0x99, 0x20,
        ])
        .unwrap();
        let mut r = BitReader::new(&bytes);
        assert!(parse_pred_weight_table(&mut r, &sps, 1, 0, false).is_err());
    }

    fn gap_sps(max_refs: u32) -> Sps {
        let mut sps = Sps::parse_nal(&[
            0x67, 0x42, 0xc0, 0x0a, 0xd9, 0x1e, 0x84, 0x00, 0x00, 0x03, 0x00, 0x04, 0x00, 0x00,
            0x03, 0x00, 0x28, 0x3c, 0x48, 0x99, 0x20,
        ])
        .unwrap();
        sps.log2_max_frame_num_minus4 = 0; // MaxFrameNum = 16
        sps.max_num_ref_frames = max_refs;
        sps.gaps_in_frame_num_value_allowed_flag = true;
        sps
    }

    fn ref_frame(frame_num: u32, long_term_idx: Option<u32>) -> DpbEntry {
        DpbEntry {
            picture: Arc::new(SharedPicture::complete(Picture::new(16, 16, 16, 16, 8, 1))),
            frame_num,
            poc: 2 * frame_num as i32,
            short_term: long_term_idx.is_none(),
            long_term: long_term_idx.is_some(),
            long_term_frame_idx: long_term_idx.unwrap_or(0),
        }
    }

    fn short_term_nums(d: &Decoder) -> Vec<u32> {
        let mut v: Vec<u32> = d
            .dpb
            .iter()
            .filter(|e| e.short_term)
            .map(|e| e.frame_num)
            .collect();
        v.sort();
        v
    }

    #[test]
    fn frame_num_gap_slides_inferred_frames_past_long_term() {
        // 8.2.5.2: frame_num jumps 5 -> 9, so frames 6, 7 and 8 are
        // inferred one by one through the sliding window. The long-term
        // frame is never evicted while a short-term one remains.
        let sps = gap_sps(3);
        let mut d = Decoder::new();
        d.dpb = vec![
            ref_frame(3, Some(0)),
            ref_frame(4, None),
            ref_frame(5, None),
        ];
        d.prev_ref_frame_num = 5;
        d.prev_frame_num = 5;
        d.fill_frame_num_gap(&sps, 9);
        assert_eq!(short_term_nums(&d), vec![7, 8]);
        assert_eq!(d.dpb.iter().filter(|e| e.long_term).count(), 1);
        assert_eq!(d.prev_ref_frame_num, 8);
    }

    #[test]
    fn frame_num_gap_across_wrap_uses_frame_num_wrap() {
        // 14 -> 2 with MaxFrameNum 16 infers 15, 0, 1. Eviction order is by
        // FrameNumWrap (8.2.4.1), so 13 and 14 leave before 15, and
        // FrameNumOffset advances by MaxFrameNum exactly once.
        let sps = gap_sps(2);
        let mut d = Decoder::new();
        d.dpb = vec![ref_frame(13, None), ref_frame(14, None)];
        d.prev_ref_frame_num = 14;
        d.prev_frame_num = 14;
        d.fill_frame_num_gap(&sps, 2);
        assert_eq!(short_term_nums(&d), vec![0, 1]);
        assert_eq!(d.prev_frame_num, 1);
        assert_eq!(d.prev_frame_num_offset, 16);
    }

    #[test]
    fn consecutive_frame_num_infers_nothing() {
        let sps = gap_sps(2);
        let mut d = Decoder::new();
        d.dpb = vec![ref_frame(4, None)];
        d.prev_ref_frame_num = 4;
        d.fill_frame_num_gap(&sps, 5);
        d.fill_frame_num_gap(&sps, 4); // non-reference picture reusing frame_num
        assert_eq!(short_term_nums(&d), vec![4]);
    }
}
