//! HEVC picture decoder (H.265 clauses 7.3 and 8).
//!
//! The decoder reconstructs one coded picture from one or more slice
//! segments, including dependent segments that continue the previous CABAC
//! state.  Tiles are reported as unsupported instead of being decoded
//! incorrectly.

use crate::bitreader::{ebsp_to_rbsp, BitReader};
use crate::cabac::{CabacDecoder, ContextModel};
use crate::contexts::*;
use crate::error::{Error, Result};
use crate::intra;
use crate::motion::{self, Motion, RefLists};
use crate::nal::{is_idr, is_irap, is_radl, is_rasl, NalHeader};
use crate::param::{Pps, Sps, Vps};
use crate::deblock;
use crate::picture::{PicInfo, Picture, PRED_INTRA, PRED_INTER, PRED_PCM, PRED_SKIP};
use crate::residual::{self, SCAN_DIAG, SCAN_HORIZ, SCAN_VERT};
use crate::sao;
use crate::slice::{SliceType};
use crate::slice_header::SliceHeader;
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
    /// Context-coded and bypass bins read while parsing.  Dividing
    /// `parse_ns` by this separates entropy cost from reconstruction cost.
    pub bins: u64,
}

impl Timings {
    pub fn total_ns(&self) -> u64 {
        self.parse_ns + self.deblock_ns + self.sao_ns
    }

    /// Nanoseconds spent per decoded bin, or zero when nothing was decoded.
    pub fn ns_per_bin(&self) -> f64 {
        if self.bins == 0 {
            0.0
        } else {
            self.parse_ns as f64 / self.bins as f64
        }
    }
}

/// Decoder state that outlives one slice segment.
///
/// A picture may be split over several independent slice segments.  Each
/// segment has its own CABAC engine and context models, but all of them write
/// into the same reconstructed picture and share its SAO parameters.
pub struct PictureSeed {
    pic: Picture,
    sao: Vec<sao::SaoInfo>,
    /// CABAC probabilities at the end of the last slice segment, needed by
    /// dependent slice segments which continue the same entropy stream.
    models: [ContextModel; NUM_CONTEXTS],
    /// Slice identity written into the picture.  Dependent segments share the
    /// preceding segment's id so prediction can cross their boundary.
    slice_id: u32,
    /// First coding tree block address not yet decoded.
    next_addr: usize,
}

/// A picture whose slice segments have not all been decoded yet.
struct Partial {
    seed: PictureSeed,
    sps: Sps,
    pps: Pps,
    /// Header of the first slice segment, which carries the picture level
    /// deblocking and SAO parameters.
    sh: SliceHeader,
    lists: RefLists,
    poc: i32,
    nal_type: u8,
}

#[derive(Default)]
pub struct Decoder {
    vps: Vec<Vps>,
    sps: Vec<Sps>,
    pps: Vec<Pps>,
    refs: Vec<Picture>,
    prev_poc_lsb: i32,
    prev_poc_msb: i32,
    have_prev: bool,
    /// Pictures that are decoded but not yet emitted, because the display
    /// order puts a picture of a smaller picture order count behind them.
    pending: Vec<Picture>,
    /// Coded video sequence number of each pending picture.  An IDR resets
    /// the picture order count to zero, so display order must be compared
    /// within a sequence first and by picture order count second.
    pending_seq: Vec<u32>,
    /// Coded video sequence counter, incremented at every IDR or BLA.
    seq: u32,
    /// Picture whose slice segments are still arriving.
    partial: Option<Partial>,
    /// Stage timings accumulated since the decoder was created.
    pub timings: Timings,
}

impl Decoder {
    pub fn new() -> Decoder {
        Decoder::default()
    }

    pub fn active_sps(&self) -> Option<&Sps> {
        self.sps.last()
    }

    pub fn active_pps(&self) -> Option<&Pps> {
        self.pps.last()
    }

    /// Decodes one NAL unit. A VCL NAL that completes a picture returns it,
    /// unless the picture has to wait for a picture of a smaller order count
    /// to be emitted first.
    pub fn decode_nal(&mut self, nal: &[u8]) -> Result<Option<Picture>> {
        let hdr = NalHeader::parse(nal).ok_or(Error::UnexpectedEof)?;
        match hdr.nal_unit_type {
            32 => {
                let vps = Vps::parse_nal(nal)?;
                self.vps.retain(|v| v.id != vps.id);
                self.vps.push(vps);
                Ok(None)
            }
            33 => {
                let sps = Sps::parse_nal(nal)?;
                self.sps.retain(|s| s.id != sps.id);
                self.sps.push(sps);
                Ok(None)
            }
            34 => {
                let pps = Pps::parse_nal(nal)?;
                self.pps.retain(|p| p.id != pps.id);
                self.pps.push(pps);
                Ok(None)
            }
            0..=31 => {
                // A slice segment that does not finish the picture returns
                // None; only a complete picture enters the reorder buffer.
                let Some(pic) = self.decode_vcl(nal, &hdr)? else {
                    return Ok(None);
                };
                if is_idr(hdr.nal_unit_type) || crate::nal::is_bla(hdr.nal_unit_type) {
                    self.seq = self.seq.wrapping_add(1);
                }
                self.pending.push(pic);
                self.pending_seq.push(self.seq);
                let reorder = self
                    .sps
                    .last()
                    .and_then(|s| s.max_num_reorder.first().copied())
                    .unwrap_or(0) as usize;
                // Bumping process (H.265 8.3.2): a picture leaves the buffer
                // once the pictures that are displayed before it are known.
                // Pictures of an earlier coded video sequence always precede
                // the current one, because an IDR resets the order count.
                if self.pending.len() > reorder {
                    let idx = (0..self.pending.len())
                        .min_by_key(|&i| (self.pending_seq[i], self.pending[i].poc))
                        .unwrap();
                    self.pending_seq.remove(idx);
                    Ok(Some(self.pending.remove(idx)))
                } else {
                    Ok(None)
                }
            }
            _ => Ok(None),
        }
    }

    /// Decodes a sequence of NAL units in decoding order.
    pub fn decode_nals(&mut self, nals: &[&[u8]]) -> Result<Vec<Picture>> {
        let mut out = Vec::new();
        let mut seen_pps = false;
        for nal in nals {
            if let Some(hdr) = NalHeader::parse(nal) {
                if hdr.nal_unit_type == 34 {
                    seen_pps = true;
                }
            }
            let _ = seen_pps;
            if let Some(pic) = self.decode_nal(nal)? {
                out.push(pic);
            }
        }
        out.extend(self.flush());
        Ok(out)
    }

    /// Decodes a byte stream in Annex B format.
    pub fn decode_annex_b(&mut self, data: &[u8]) -> Result<Vec<Picture>> {
        let mut out = Vec::new();
        for nal in crate::nal::split_annex_b(data) {
            if let Some(pic) = self.decode_nal(nal)? {
                out.push(pic);
            }
        }
        out.extend(self.flush());
        Ok(out)
    }

    /// Emits every picture still held back for display order.
    pub fn flush(&mut self) -> Vec<Picture> {
        let mut out: Vec<(u32, Picture)> = std::mem::take(&mut self.pending)
            .into_iter()
            .zip(std::mem::take(&mut self.pending_seq))
            .map(|(p, s)| (s, p))
            .collect();
        out.sort_by_key(|(s, p)| (*s, p.poc));
        out.into_iter().map(|(_, p)| p).collect()
    }

    fn decode_vcl(&mut self, nal: &[u8], hdr: &NalHeader) -> Result<Option<Picture>> {
        let pps_id = peek_pps_id(nal, hdr)?;
        let pps = self
            .pps
            .iter()
            .find(|p| p.id == pps_id)
            .cloned()
            .ok_or(Error::InvalidParameterSet("missing pps"))?;
        let sps = self
            .sps
            .iter()
            .find(|s| s.id == pps.sps_id)
            .cloned()
            .ok_or(Error::InvalidParameterSet("missing sps"))?;
        let pic_size = sps.pic_width_in_ctbs() * sps.pic_height_in_ctbs();
        let sh = SliceHeader::parse(nal, &sps, &pps, pic_size)?;
        if crate::trace::enabled("OC_SLICE") {
            eprintln!(
                "slice addr {} tiles {} wpp {} type {:?} poc {} eps {:?}",
                sh.segment_address, pps.tiles_enabled, pps.entropy_coding_sync_enabled,
                sh.slice_type, sh.poc_lsb, sh.entry_point_offsets
            );
        }
        let ctbs = pic_size as usize;

        if sh.first_slice_segment {
            if self.partial.is_some() {
                return Err(Error::Decode(
                    "new picture started before the previous one was complete",
                ));
            }
            if sh.segment_address != 0 {
                return Err(Error::Decode("first slice segment does not start at ctb 0"));
            }
            let poc = self.compute_poc(hdr, &sh, &sps);
            if is_idr(hdr.nal_unit_type) {
                self.refs.clear();
            }
            let slice_qp = 26 + pps.init_qp_minus26 + sh.slice_qp_delta;
            let lists = self.build_ref_lists(&sh, &sps, poc);
            let (seed, timings) = decode_slice(
                nal, &sps, &pps, &sh, slice_qp, poc, &self.refs, &lists, None,
                sh.segment_address + 1,
            )?;
            self.add_timings(timings);
            if seed.next_addr == 0 || seed.next_addr > ctbs {
                return Err(Error::Decode("slice segment covered an invalid ctb range"));
            }
            if seed.next_addr == ctbs && !(sps.separate_colour_plane && sh.colour_plane_id != 2) {
                let pic = self.complete_picture(
                    seed, &sps, &pps, &sh, &lists, poc, hdr.nal_unit_type,
                );
                return Ok(Some(pic));
            }
            self.partial = Some(Partial {
                seed,
                sps,
                pps,
                sh,
                lists,
                poc,
                nal_type: hdr.nal_unit_type,
            });
            return Ok(None);
        }

        let partial = self
            .partial
            .take()
            .ok_or(Error::Decode("slice segment without a first slice segment"))?;
        if pps.id != partial.pps.id || sps.id != partial.sps.id {
            return Err(Error::InvalidParameterSet(
                "parameter set changed inside a picture",
            ));
        }
        let expected_addr = if partial.sps.separate_colour_plane {
            0
        } else {
            partial.seed.next_addr
        };
        if sh.segment_address as usize != expected_addr {
            return Err(Error::Decode("slice segments are not contiguous"));
        }
        // A dependent segment carries only its address; every other header
        // field and its CABAC probabilities are inherited.  Independent
        // segments carry a full header but must agree on picture filters.
        let (effective_sh, slice_qp, slice_id) = if sh.dependent {
            let mut merged = partial.sh.clone();
            merged.dependent = true;
            merged.segment_address = sh.segment_address;
            merged.header_byte_offset = sh.header_byte_offset;
            // A dependent segment inherits the first segment's entry points:
            // the PPS only codes them for independent segments.
            if sh.num_entry_point_offsets == 0 {
                merged.num_entry_point_offsets = partial.sh.num_entry_point_offsets;
                merged.entry_point_offsets = partial.sh.entry_point_offsets.clone();
            }
            let qp = 26 + pps.init_qp_minus26 + partial.sh.slice_qp_delta;
            (merged, qp, partial.seed.slice_id)
        } else {
            let first_sh = &partial.sh;
            if !partial.sps.separate_colour_plane
                && (sh.sao_luma != first_sh.sao_luma
                    || sh.sao_chroma != first_sh.sao_chroma
                    || sh.deblocking_disabled != first_sh.deblocking_disabled
                    || sh.beta_offset_div2 != first_sh.beta_offset_div2
                    || sh.tc_offset_div2 != first_sh.tc_offset_div2
                    || sh.loop_filter_across_slices != first_sh.loop_filter_across_slices)
            {
                return Err(Error::Unsupported(
                    "filter parameters changing between slice segments",
                ));
            }
            let qp = 26 + pps.init_qp_minus26 + sh.slice_qp_delta;
            (sh.clone(), qp, sh.segment_address + 1)
        };

        let Partial { seed, sps, pps, sh: first_sh, lists, poc, nal_type } = partial;
        let (seed, timings) = decode_slice(
            nal, &sps, &pps, &effective_sh, slice_qp, poc, &self.refs, &lists,
            Some(seed), slice_id,
        )?;
        self.add_timings(timings);
        if seed.next_addr <= effective_sh.segment_address as usize || seed.next_addr > ctbs {
            return Err(Error::Decode("slice segment covered an invalid ctb range"));
        }
        if seed.next_addr == ctbs && !(sps.separate_colour_plane && effective_sh.colour_plane_id != 2) {
            let pic = self.complete_picture(
                seed, &sps, &pps, &first_sh, &lists, poc, nal_type,
            );
            return Ok(Some(pic));
        }
        self.partial = Some(Partial {
            seed,
            sps,
            pps,
            sh: first_sh,
            lists,
            poc,
            nal_type,
        });
        Ok(None)
    }

    fn add_timings(&mut self, t: Timings) {
        self.timings.parse_ns = self.timings.parse_ns.saturating_add(t.parse_ns);
        self.timings.deblock_ns = self.timings.deblock_ns.saturating_add(t.deblock_ns);
        self.timings.sao_ns = self.timings.sao_ns.saturating_add(t.sao_ns);
        self.timings.bins = self.timings.bins.saturating_add(t.bins);
    }

    /// Applies the in-loop filters and inserts a finished picture into the DPB.
    fn complete_picture(
        &mut self,
        seed: PictureSeed,
        sps: &Sps,
        pps: &Pps,
        sh: &SliceHeader,
        lists: &RefLists,
        poc: i32,
        nal_type: u8,
    ) -> Picture {
        let (mut pic, timings) = finish_picture(seed.pic, &seed.sao, sps, pps, sh);
        self.timings.deblock_ns = self.timings.deblock_ns.saturating_add(timings.deblock_ns);
        self.timings.sao_ns = self.timings.sao_ns.saturating_add(timings.sao_ns);
        pic.ref_poc = lists.poc.clone();
        pic.lt_ref = lists.long_term.clone();
        pic.poc = poc;
        if !is_rasl(nal_type) && !is_radl(nal_type) {
            self.refs.push(pic.clone());
            // H.265 C.5.3: a picture stays in the decoded picture buffer
            // while the current reference picture set names it. The set holds
            // the pictures this slice uses directly and also the ones only
            // later pictures use, so testing it keeps every reference that a
            // picture decoded later still needs.
            let mut keep: Vec<i32> = lists.rps.clone();
            keep.push(poc);
            self.refs.retain(|p| keep.contains(&p.poc));
        }
        pic
    }

    /// Builds the reference picture lists of the slice (H.265 8.3.4).
    fn build_ref_lists(&self, sh: &SliceHeader, sps: &Sps, poc: i32) -> RefLists {
        let max_lsb = 1i32 << sps.log2_max_poc_lsb;
        let mut past: Vec<(i32, bool)> = Vec::new();
        let mut future: Vec<(i32, bool)> = Vec::new();
        if let Some(rps) = &sh.short_term_rps {
            for i in 0..rps.num_negative_pics as usize {
                if !rps.used_s0.get(i).copied().unwrap_or(false) {
                    continue;
                }
                let delta = rps.delta_poc_s0.get(i).copied().unwrap_or(0) as i32;
                past.push((poc - delta, false));
            }
            for i in 0..rps.num_positive_pics as usize {
                if !rps.used_s1.get(i).copied().unwrap_or(false) {
                    continue;
                }
                let delta = rps.delta_poc_s1.get(i).copied().unwrap_or(0) as i32;
                future.push((poc + delta, false));
            }
        }
        let before: Vec<(i32, bool)> = past.iter().chain(future.iter()).copied().collect();
        let poc_lsb = sh.poc_lsb as i32;
        let mut long_term: Vec<(i32, bool)> = Vec::new();
        for lt in &sh.long_term_refs {
            if !lt.used {
                continue;
            }
            let lsb = lt.poc_lsb as i32;
            let own = poc_lsb_lt_poc(lsb, poc_lsb, poc, max_lsb);
            let lt_poc = own - lt.delta_poc_msb_cycle as i32 * max_lsb;
            long_term.push((lt_poc, true));
        }
        let after_start = past.len();
        let num_total = before.len() + long_term.len();
        let mut lists = RefLists::default();
        if num_total == 0 {
            return lists;
        }
        let num_ref = [sh.num_ref_idx_l0 as usize, sh.num_ref_idx_l1 as usize];
        let num_lists = if sh.slice_type == SliceType::B { 2 } else { 1 };
        for l in 0..num_lists {
            // List 1 starts with the reference pictures of a greater picture
            // order count (H.265 8.3.4).
            let mut temp = Vec::with_capacity(num_total);
            if l == 1 {
                temp.extend_from_slice(&before[after_start..]);
                temp.extend_from_slice(&before[..after_start]);
            } else {
                temp.extend_from_slice(&before);
            }
            temp.extend_from_slice(&long_term);
            let temp_len = temp.len();
            // Explicit list modification (7.3.6.2) permutes the temporary list.
            let modification = if l == 0 {
                &sh.list_modification_l0
            } else {
                &sh.list_modification_l1
            };
            let permuted: Vec<(i32, bool)> = if modification.is_empty() {
                temp.clone()
            } else {
                modification
                    .iter()
                    .map(|&i| temp[(i as usize).min(temp_len - 1)])
                    .collect()
            };
            let n = permuted.len();
            for i in 0..num_ref[l] {
                lists.poc[l].push(permuted[i % n].0);
                lists.long_term[l].push(permuted[i % n].1);
            }
        }
        // Locate the pictures of every list entry in the decoded picture buffer.
        for l in 0..2 {
            for i in 0..lists.poc[l].len() {
                let target = lists.poc[l][i];
                let idx = self
                    .refs
                    .iter()
                    .rposition(|pic| pic.poc == target);
                lists.index[l].push(idx);
            }
        }
        let col_list = if sh.slice_type == SliceType::B && !sh.collocated_from_l0 {
            1
        } else {
            0
        };
        lists.collocated = sh
            .collocated_ref_idx
            .try_into()
            .ok()
            .and_then(|i: usize| lists.index[col_list].get(i).copied().flatten());
        // Every picture the set names has to survive, no matter whether this
        // slice uses it directly, because later slices may still need it.
        if let Some(rps) = &sh.short_term_rps {
            for i in 0..rps.num_negative_pics as usize {
                let delta = rps.delta_poc_s0.get(i).copied().unwrap_or(0) as i32;
                lists.rps.push(poc - delta);
            }
            for i in 0..rps.num_positive_pics as usize {
                let delta = rps.delta_poc_s1.get(i).copied().unwrap_or(0) as i32;
                lists.rps.push(poc + delta);
            }
        }
        for &(p, _) in &long_term {
            lists.rps.push(p);
        }
        lists
    }
    fn compute_poc(&mut self, hdr: &NalHeader, sh: &SliceHeader, sps: &Sps) -> i32 {
        let max_lsb = 1i32 << sps.log2_max_poc_lsb;
        let lsb = sh.poc_lsb as i32;
        let idr = is_idr(hdr.nal_unit_type);
        let irap = is_irap(hdr.nal_unit_type);
        let poc = if idr {
            0
        } else if irap {
            lsb
        } else if !self.have_prev {
            lsb
        } else if lsb < self.prev_poc_lsb && self.prev_poc_lsb - lsb >= max_lsb / 2 {
            self.prev_poc_msb + max_lsb + lsb
        } else if lsb > self.prev_poc_lsb && lsb - self.prev_poc_lsb > max_lsb / 2 {
            self.prev_poc_msb - max_lsb + lsb
        } else {
            self.prev_poc_msb + lsb
        };
        if idr {
            self.prev_poc_lsb = 0;
            self.prev_poc_msb = 0;
        } else {
            self.prev_poc_lsb = lsb;
            self.prev_poc_msb = poc - lsb;
        }
        self.have_prev = true;
        poc
    }

    /// Reference pictures currently held by the decoded picture buffer.
    pub fn references(&self) -> &[Picture] {
        &self.refs
    }
}

/// Long term reference POC derived from its LSB (H.265 8.3.2).
fn poc_lsb_lt_poc(lsb: i32, poc_lsb: i32, poc: i32, max_lsb: i32) -> i32 {
    let mut value = lsb;
    if lsb > poc_lsb {
        value -= max_lsb;
    }
    value + poc - poc_lsb
}

/// H.265 8.6.3: which scaling list a transform block of this size and
/// component uses. Chroma blocks always pick a chroma matrix; 32x32 blocks
/// select luma-intra or luma-inter.
fn scaling_matrix_id(cidx: usize, log2_tb: u32, intra: bool) -> usize {
    let mut matrix_id = if log2_tb == 5 { 0 } else { cidx };
    if !intra {
        matrix_id += if log2_tb < 5 { 3 } else { 1 };
    }
    matrix_id
}

fn peek_pps_id(nal: &[u8], hdr: &NalHeader) -> Result<u32> {
    let rbsp = ebsp_to_rbsp(nal);
    if rbsp.len() < 3 {
        return Err(Error::UnexpectedEof);
    }
    let mut r = BitReader::new(&rbsp[2..]);
    r.bit()?;
    if is_irap(hdr.nal_unit_type) {
        r.bit()?;
    }
    r.ue()
}

fn decode_slice(
    nal: &[u8],
    sps: &Sps,
    pps: &Pps,
    sh: &SliceHeader,
    slice_qp: i32,
    poc: i32,
    refs: &[Picture],
    lists: &RefLists,
    seed: Option<PictureSeed>,
    slice_id: u32,
) -> Result<(PictureSeed, Timings)> {
    let started = std::time::Instant::now();
    if crate::trace::enabled("OC_PICMARK") {
        eprintln!("PICSTART poc {} type {:?} bytes {}", poc, sh.slice_type, nal.len());
    }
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
    let rbsp = ebsp_to_rbsp(nal);
    if crate::trace::enabled("OC_NAL") {
        eprintln!("ebsp {} bytes: {:02x?}", nal.len(), nal);
        eprintln!("rbsp {} bytes: {:02x?}", rbsp.len(), rbsp);
        eprintln!("header_byte_offset {}", sh.header_byte_offset);
    }
    if crate::trace::enabled("OC_SLH") {
        eprintln!(
            "sh rbsp {:02x?} type {:?} poc_lsb {} num_ref {} {} qp_delta {} hdr {} merge_cand {} tmvp {} collocated_from_l0 {} ref_idx {} rps {:?} lt {}",
            &rbsp[..rbsp.len().min(12)],
            sh.slice_type,
            sh.poc_lsb,
            sh.num_ref_idx_l0,
            sh.num_ref_idx_l1,
            sh.slice_qp_delta,
            sh.header_byte_offset,
            sh.max_num_merge_cand,
            sh.temporal_mvp,
            sh.collocated_from_l0,
            sh.collocated_ref_idx,
            sh.short_term_rps.as_ref().map(|r| (r.num_negative_pics, r.num_positive_pics, r.delta_poc_s0.clone(), r.delta_poc_s1.clone(), r.used_s0.clone(), r.used_s1.clone())),
            sh.long_term_refs.len()
        );
    }
    if sh.header_byte_offset >= rbsp.len() {
        return Err(Error::UnexpectedEof);
    }
    let ctb = sps.ctb_size() as usize;
    let wctb = sps.pic_width_in_ctbs() as usize;
    let n = wctb * sps.pic_height_in_ctbs() as usize;
    // Independent slice segments start with fresh CABAC contexts but share
    // the partially reconstructed picture and its SAO parameters.
    let (mut pic, sao_buf, seed_models) = match seed {
        Some(s) => (s.pic, s.sao, Some(s.models)),
        None => {
            let mut pic = Picture::new(
            sps.width as usize,
            sps.height as usize,
            sps.bit_depth_luma,
            sps.chroma_format_idc,
        );
            let (visible_width, visible_height) = sps.crop_window();
            pic.visible_width = visible_width as usize;
            pic.visible_height = visible_height as usize;
            pic.poc = poc;
            // The deblocking filter needs the reference lists to compare pictures.
            pic.ref_poc = lists.poc.clone();
            pic.lt_ref = lists.long_term.clone();
            (pic, vec![sao::SaoInfo::default(); if sps.separate_colour_plane { 3 * n } else { n }], None)
        }
    };
    // Separate colour planes decode against their own PicInfo snapshot.
    if sps.separate_colour_plane {
        let plane = sh.colour_plane_id as usize;
        pic.info = pic.infos[plane]
            .take()
            .unwrap_or_else(|| PicInfo::new(pic.width, pic.height));
    }
    // A dependent slice segment continues the previous CABAC probability
    // state; every independent segment starts from the standard tables.
    let models = if sh.dependent {
        seed_models.ok_or(Error::Decode("dependent slice segment without a seed"))?
    } else {
        init_contexts(init_type, slice_qp)
    };
    let (column_bd, row_bd) = if pps.tiles_enabled {
        pps.tile_layout(wctb as u32, sps.pic_height_in_ctbs())
    } else {
        (Vec::new(), Vec::new())
    };
    let mut d = Dec {
        sps,
        pps,
        sh,
        refs,
        lists,
        cabac: CabacDecoder::new(&rbsp[sh.header_byte_offset..]),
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
        ctb_count: n,
        chroma_off_cb: 0,
        chroma_off_cr: 0,
        cu_chroma_qp_offset_coded: false,
        res_scale_val: [0, 0],
        luma_res: None,
        pred_mode: PRED_INTRA,
        part: PART_2NX2N,
        intra_split: false,
        intra_luma: [1; 4],
        intra_chroma: 1,
        max_trafo_depth: 0,
        cu_transquant_bypass: false,
        next_tu: 1,
        merge_flag: false,
        sao: sao_buf,
        res_scratch: [0; 1024],
        res_out: [0; 1024],
        default_weights: crate::slice_header::PredWeight::default(),
        pred: motion::Pred {
            w: [0; 3],
            h: [0; 3],
            data: [Vec::new(), Vec::new(), Vec::new()],
        },
        pred_scratch: motion::Scratch::new(),
        tile_columns: column_bd.clone(),
        tile_rows: row_bd.clone(),
    };
    // Wavefront parallel processing splits the slice data into one CABAC
    // substream per coding tree block row (H.265 7.3.6.1, 9.3.1). Each row
    // starts at its entry point and at the context state left behind after
    // the second block of the row above. Tiles additionally start a substream
    // at the first row of every tile of the slice segment other than the one
    // holding slice_segment_address; those entry points are indexed by
    // `tile_row * tiles_across + tile` over the tile grid.
    let wpp = pps.entropy_coding_sync_enabled;
    let ntiles = if pps.tiles_enabled {
        column_bd.len().max(1) * row_bd.len().max(1)
    } else {
        0
    };
    let mut entry_starts: Vec<usize> = vec![sh.header_byte_offset];
    if wpp || pps.tiles_enabled {
        // Each entry point is a byte count inside the escaped stream, so it
        // addresses a position in `nal`, not in the unescaped `rbsp`. Walk the
        // escaped stream from the start of the slice data instead of using the
        // offsets directly: that also skips any emulation prevention bytes the
        // range covers, which is what the reference decoder does.
        let mut pos = sh.header_byte_offset;
        for &off in &sh.entry_point_offsets {
            pos += off as usize + 1;
            entry_starts.push(pos);
        }
        if crate::trace::enabled("OC_CTU") {
            eprintln!("ENTRY offsets {:?} starts {:?} rbsp {} nal {} tiles {} wpp {}",
                sh.entry_point_offsets, entry_starts, rbsp.len(), nal.len(), ntiles, wpp);
        }
    }
    let map = if wpp || pps.tiles_enabled {
        crate::bitreader::ebsp_map(nal)
    } else {
        Vec::new()
    };
    // Converts a position in the escaped stream to the matching position in
    // the unescaped stream the CABAC engine reads from.
    let to_rbsp = |pos: &usize| -> usize { *map.get(*pos).unwrap_or(&rbsp.len()) };

    let mut saved_models: Option<[ContextModel; NUM_CONTEXTS]> = None;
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
    // A slice segment covers the run of coding tree blocks from
    // slice_segment_address up to but not including the address of the next
    // segment, in tile scan order. `end_of_slice_segment_flag` normally stops
    // the loop first; the `next_addr` bound also guards against running past
    // the segment when the flag is missing.
    let mut next_addr = sh.segment_address as usize;
    // Number of tile-grid columns, needed to index entry points by tile.
    let tiles_across = column_bd.len().max(1);
    // Index of the tile holding slice_segment_address: entry points only exist
    // for the other tiles of this segment, in tile order.
    let start_tile = if pps.tiles_enabled {
        pps.tile_of(wctb as u32, &column_bd, &row_bd, sh.segment_address) as usize
    } else {
        0
    };
    // Trim the walk to the segment. Both lists start at the tile holding
    // slice_segment_address: tile scan order is contiguous there, so its first
    // entry is slice_segment_address itself.
    let (tile_order, after) = if pps.tiles_enabled {
        let base = pps.tile_origin(
            wctb as u32,
            &column_bd,
            &row_bd,
            (start_tile % tiles_across) as u32,
            (start_tile / tiles_across) as u32,
        ) as usize;
        let at = tile_order
            .iter()
            .position(|&a| a == base)
            .ok_or(Error::Decode("slice_segment_address is outside the picture"))?;
        let mut tail = tile_order.split_off(at);
        // The coding tree block after the segment is the first one of the
        // next tile, unless the segment ends with the picture.
        let mut cbs = 0usize;
        for t in start_tile..start_tile + sh.num_entry_point_offsets as usize + 1 {
            if t >= ntiles {
                break;
            }
            cbs += column_bd[t % tiles_across] as usize * row_bd[t / tiles_across] as usize;
        }
        let after = tail.get(cbs).copied().unwrap_or(n);
        // H.265 7.4.7.1: with tiles and without wavefronts
        // num_entry_point_offsets is the number of tiles in the segment minus
        // one, so the segment cannot hold more tiles than that.
        if !wpp {
            tail.truncate(cbs);
        }
        (tail, after)
    } else {
        (tile_order.split_off(sh.segment_address as usize), n)
    };
    debug_assert_eq!(tile_order.first().copied(), Some(sh.segment_address as usize));
    for (idx, &addr) in tile_order.iter().enumerate() {
        let x = (addr % wctb) * ctb;
        let y = (addr / wctb) * ctb;
        // Mark the CTB before decoding it so neighbours decoded later can
        // tell whether they belong to this slice segment.
        let tile_id = if pps.tiles_enabled {
            pps.tile_of(wctb as u32, &column_bd, &row_bd, addr as u32)
        } else {
            0
        };
        d.pic.info.fill_rect(x, y, ctb, ctb, |info, i| {
            info.slice_id[i] = slice_id;
            info.tile_id[i] = tile_id;
        });
        // Tiles start their own CABAC substream at the first row of the tile,
        // with fresh contexts (H.265 9.3.1). A segment may hold several whole
        // tiles; the entry points cover the tiles after the one holding
        // slice_segment_address.
        let new_tile = pps.tiles_enabled
            && idx > 0
            && pps.tile_of(wctb as u32, &column_bd, &row_bd, addr as u32)
                != pps.tile_of(wctb as u32, &column_bd, &row_bd, tile_order[idx - 1] as u32);
        if new_tile {
            let tile = pps.tile_of(wctb as u32, &column_bd, &row_bd, addr as u32) as usize;
            let tile_row = tile / tiles_across;
            // WPP adds one entry point per row of every tile; tiles alone add
            // one per tile of the segment after the first.
            let slot = if wpp {
                tile_row * tiles_across + tile
            } else {
                tile - start_tile
            };
            if slot > 0 {
                let start = *entry_starts
                    .get(slot)
                    .ok_or(Error::Cabac("missing tile entry point"))?;
                let at = to_rbsp(&start);
                d.cabac = CabacDecoder::new(&rbsp[at.min(rbsp.len() - 1)..]);
                d.models = init_contexts(init_type, slice_qp);
                // A tile starts a fresh context: the quantization group
                // predictor restarts from the slice QP (H.265 8.6.1.2).
                d.first_qp_group = true;
                d.last_qpy = slice_qp;
                if crate::trace::enabled("OC_CTU") {
                    eprintln!("TILE {} slot {} start {} rbsp {}", tile, slot, start, at);
                }
            }
        }
        if wpp && addr % wctb == 0 {
            // Within a slice segment the wavefront entry points are indexed by
            // tile row, then by the tile column counted from the segment's
            // first tile.
            let row = addr / wctb;
            let tile = pps.tile_of(wctb as u32, &column_bd, &row_bd, addr as u32) as usize;
            let tile_row = if pps.tiles_enabled { tile / tiles_across } else { 0 };
            let slot = if pps.tiles_enabled {
                tile_row * tiles_across + tile
            } else {
                row
            };
            let escaped = *entry_starts
                .get(slot)
                .ok_or(Error::Cabac("missing wavefront entry point"))?;
            let start = to_rbsp(&escaped);
            if crate::trace::enabled("OC_CTU") {
                eprintln!("WPPROW {} slot {} start {} bytes {:02x?}", row, slot, start, &rbsp[start.min(rbsp.len()-1)..(start+6).min(rbsp.len())]);
            }
            // A tile boundary already switched the engine and reset the
            // contexts, so the wavefront state only applies mid-tile.
            if !new_tile {
                if let Some(models) = saved_models {
                    if !crate::trace::enabled("OC_WPPNOWCTX") {
                        d.models = models;
                        if crate::trace::enabled("OC_CTU") {
                            eprintln!("WPPCTX row {} state {} mps {}", row, d.models[0].state, d.models[0].mps);
                        }
                    }
                    d.cabac = CabacDecoder::new(&rbsp[start.min(rbsp.len() - 1)..]);
                }
            }
        }
        if trace_ctu {
            eprintln!("ctu {} ({},{}) bit {} byte {}", addr, x, y, d.cabac.bit_position(), d.cabac.byte_position());
        }
        if sh.sao_luma || sh.sao_chroma {
            d.read_sao(addr)?;
        }
        d.coding_quadtree(x, y, sps.log2_ctb)?;
        let end = d.terminate();
        if trace_ctu {
            eprintln!("  end_of_slice {} bit {}", end, d.cabac.bit_position());
        }
        // The next segment continues at this block's successor in tile scan
        // order, which is not `addr + 1` once tiles are in use. Without tiles
        // the order is raster, so the two agree. A segment that stops at a
        // tile boundary leaves `after` pointing at the next tile's first
        // block.
        next_addr = if pps.tiles_enabled && idx + 1 == tile_order.len() {
            after
        } else {
            tile_order.get(idx + 1).copied().unwrap_or(after)
        };
        if end != 0 {
            break;
        }
        // With wavefront parallel processing every CTB row is its own CABAC
        // substream.  The row ends with an explicit one bit before the next
        // entry point, which is distinct from end_of_slice_segment_flag.
        let next = tile_order.get(idx + 1).copied();
        if wpp
            && next.is_some_and(|a| a / wctb != addr / wctb)
            && d.terminate() == 0
        {
            return Err(Error::Cabac("missing end_of_substream_one_bit"));
        }
        // Context state for the row below is taken after its second block.
        if wpp && addr % wctb == 1 {
            saved_models = Some(d.models);
        }
    }
    if crate::trace::enabled("OC_CTU") {
        let total = rbsp.len() * 8;
        let used = sh.header_byte_offset * 8 + d.cabac.bit_position();
        eprintln!("cabac end bit {} rbsp bits {} trailing {:?}", used, total, &rbsp[sh.header_byte_offset..]);
    }
    let timings = Timings {
        parse_ns: started.elapsed().as_nanos() as u64,
        bins: d.cabac.bins() as u64,
        ..Timings::default()
    };
    if sps.separate_colour_plane {
        let plane = sh.colour_plane_id as usize;
        let (w, h) = (d.pic.width, d.pic.height);
        d.pic.infos[plane] = Some(std::mem::replace(&mut d.pic.info, PicInfo::new(w, h)));
    }
    Ok((
        PictureSeed {
            pic: d.pic,
            sao: d.sao,
            models: d.models,
            slice_id,
            next_addr,
        },
        timings,
    ))
}

/// Copies PCM coding unit samples of one plane back from the
/// post-deblocking snapshot taken before SAO, undoing any SAO offset
/// applied to them.
fn restore_pcm_plane(
    pic: &mut Picture,
    c: usize,
    pcm_cells: &[u8],
    width4: usize,
    height4: usize,
    src: &[u16],
) {
    let (sx, sy) = (pic.shift_x(c), pic.shift_y(c));
    let plane_w = pic.plane(c).width;
    let plane_h = pic.plane(c).height;
    for y4 in 0..height4 {
        for x4 in 0..width4 {
            if pcm_cells[y4 * width4 + x4] == 0 {
                continue;
            }
            let (x0, y0) = ((x4 * 4) >> sx, (y4 * 4) >> sy);
            let (x1, y1) = (((x4 + 1) * 4 >> sx).min(plane_w), (((y4 + 1) * 4 >> sy)).min(plane_h));
            for yy in y0..y1 {
                let row = yy * plane_w;
                pic.plane_mut(c).data[row + x0..row + x1]
                    .copy_from_slice(&src[row + x0..row + x1]);
            }
        }
    }
}

/// Copies PCM coding unit samples back from the post-deblocking snapshot
/// taken before SAO, undoing any SAO offset applied to them.
fn restore_pcm_samples(pic: &mut Picture, src: &(Vec<u16>, Vec<u16>, Vec<u16>)) {
    let mono = pic.chroma_format_idc == 0;
    let (width4, height4) = (pic.info.width4, pic.info.height4);
    let pcm_cells = pic.info.pcm.clone();
    for c in 0..3 {
        if c > 0 && mono {
            break;
        }
        let src_c = match c {
            0 => &src.0,
            1 => &src.1,
            _ => &src.2,
        };
        restore_pcm_plane(pic, c, &pcm_cells, width4, height4, src_c);
    }
}

/// Applies the in-loop filters once every slice segment of a picture is in.
///
/// The parameters come from the first slice segment's header; a stream that
/// changes deblocking or SAO parameters per segment is not handled yet.
fn finish_picture(
    mut pic: Picture,
    sao_buf: &[sao::SaoInfo],
    sps: &Sps,
    pps: &Pps,
    sh: &SliceHeader,
) -> (Picture, Timings) {
    let deblock = if pps.deblocking_filter_control_present {
        !sh.deblocking_disabled
    } else {
        !pps.deblocking_filter_disabled
    } && !crate::trace::enabled("OC_NODEBLOCK");
    let (sub_w, sub_h) = Picture::subsampling(sps.chroma_format_idc);
    let params = deblock::Params {
        sub_w,
        sub_h,
        chroma_420: sps.chroma_format_idc == 1,
        pcm_loop_filter_disabled: sps.pcm_loop_filter_disabled,
        beta_offset: sh.beta_offset_div2 * 2,
        tc_offset: sh.tc_offset_div2 * 2,
        cb_qp_offset: pps.cb_qp_offset,
        cr_qp_offset: pps.cr_qp_offset,
        filter_across_slices: sh.loop_filter_across_slices,
        filter_across_tiles: if pps.tiles_enabled {
            Some(pps.loop_filter_across_tiles)
        } else {
            None
        },
        width_ctb: sps.pic_width_in_ctbs() as usize,
        height_ctb: sps.pic_height_in_ctbs() as usize,
        tile_columns: {
            let (columns, _) = pps.tile_layout(sps.pic_width_in_ctbs(), sps.pic_height_in_ctbs());
            columns
                .iter()
                .scan(0usize, |acc, &w| {
                    *acc += w as usize;
                    Some(*acc)
                })
                .collect::<Vec<_>>()
        },
        tile_rows: {
            let (_, rows) = pps.tile_layout(sps.pic_width_in_ctbs(), sps.pic_height_in_ctbs());
            rows.iter()
                .scan(0usize, |acc, &h| {
                    *acc += h as usize;
                    Some(*acc)
                })
                .collect::<Vec<_>>()
        },
    };
    let mut timings = Timings::default();
    if sps.separate_colour_plane {
        // One SAO parameter set per plane, merged into per-component slots.
        let n = sao_buf.len() / 3;
        let mut merged = vec![sao::SaoInfo::default(); n];
        for addr in 0..n {
            for c in 0..3 {
                let src = &sao_buf[c * n + addr];
                merged[addr].offsets[c] = src.offsets[0];
                merged[addr].set_offset_type(c, src.offset_type(0));
                merged[addr].band_position[c] = src.band_position[0];
                merged[addr].set_edge_class(c, src.edge_class(0));
            }
        }
        for c in 0..3 {
            let info_c = pic.infos[c]
                .take()
                .unwrap_or_else(|| PicInfo::new(pic.width, pic.height));
            if deblock {
                let t = std::time::Instant::now();
                deblock::filter_plane(&mut pic, &params, c, &info_c);
                timings.deblock_ns = timings
                    .deblock_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            }
            if sps.sao_enabled && !crate::trace::enabled("OC_NOSAO") {
                let snap = if sps.pcm_loop_filter_disabled
                    && info_c.pcm.iter().any(|&v| v != 0)
                {
                    Some(pic.plane(c).data.clone())
                } else {
                    None
                };
                let t = std::time::Instant::now();
                sao::apply(
                    &mut pic,
                    &merged,
                    sps.log2_ctb,
                    true,
                    true,
                    sh.loop_filter_across_slices,
                    Some(c),
                    Some(&info_c),
                );
                if let Some(src) = &snap {
                    restore_pcm_plane(&mut pic, c, &info_c.pcm, info_c.width4, info_c.height4, src);
                }
                timings.sao_ns = timings
                    .sao_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            }
            pic.infos[c] = Some(info_c);
        }
        pic.info = pic.infos[2]
            .take()
            .unwrap_or_else(|| PicInfo::new(pic.width, pic.height));
        return (pic, timings);
    }
    if deblock && !crate::trace::enabled("OC_NODEBLOCK") {
        let t = std::time::Instant::now();
        deblock::filter(&mut pic, &params);
        timings.deblock_ns = t.elapsed().as_nanos() as u64;
    }
    if (sh.sao_luma || sh.sao_chroma) && !crate::trace::enabled("OC_NOSAO") {
        let t = std::time::Instant::now();
        // PCM samples are exempt from SAO when the SPS disables loop
        // filtering for them (H.265 8.7.3): snapshot the post-deblock
        // picture and put the PCM rectangles back afterwards.
        let pcm_snapshot = if sps.pcm_loop_filter_disabled
            && pic.info.pcm.iter().any(|&v| v != 0)
        {
            Some((pic.y.data.clone(), pic.u.data.clone(), pic.v.data.clone()))
        } else {
            None
        };
        sao::apply(
            &mut pic,
            sao_buf,
            sps.log2_ctb,
            sh.sao_luma,
            sh.sao_chroma,
            sh.loop_filter_across_slices,
            None,
            None,
        );
        if let Some(src) = &pcm_snapshot {
            restore_pcm_samples(&mut pic, src);
        }
        timings.sao_ns = t.elapsed().as_nanos() as u64;
    }
    (pic, timings)
}

struct Dec<'a> {
    sps: &'a Sps,
    pps: &'a Pps,
    sh: &'a SliceHeader,
    /// Decoded picture buffer; reference list entries index into it.
    refs: &'a [Picture],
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
    luma_res: Option<(usize, usize, u32, Vec<i32>)>,
    pred_mode: u8,
    part: u8,
    intra_split: bool,
    intra_luma: [u8; 4],
    intra_chroma: u8,
    max_trafo_depth: u32,
    cu_transquant_bypass: bool,
    next_tu: u32,
    /// Sample adaptive offset parameters of every coding tree block.
    sao: Vec<sao::SaoInfo>,
    /// Scratch for the coefficients of the transform block being decoded.
    /// Reused across blocks so a transform block costs no allocation.
    res_scratch: [i32; 1024],
    /// Scratch for the reconstructed residual samples of the block.
    res_out: [i32; 1024],
    /// Default weight table used when the slice codes none.
    default_weights: crate::slice_header::PredWeight,
    /// Reused prediction buffers for inter prediction units.
    pred: motion::Pred,
    pred_scratch: motion::Scratch,
    /// Tile column and row widths, computed once per slice segment.  The
    /// neighbour availability checks run for every block, and recomputing the
    /// layout there allocated two vectors per call.
    tile_columns: Vec<u32>,
    tile_rows: Vec<u32>,
}

/// Copies one prediction unit's samples into the picture, row at a time so
/// the writes run over contiguous slices instead of one bounds-checked index
/// per sample.
fn write_pred(pic: &mut Picture, xp: usize, yp: usize, npbw: usize, npbh: usize, pred: &motion::Pred) {
    let (w, h) = (pic.width, pic.height);
    let pw = pred.w[0];
    let rows = npbh.min(h.saturating_sub(yp));
    let cols = npbw.min(w.saturating_sub(xp));
    for y in 0..rows {
        let src = &pred.data[0][y * pw..y * pw + cols];
        let base = (yp + y) * w + xp;
        pic.y.data[base..base + cols].copy_from_slice(src);
    }
    let (cw, ch) = (pred.w[1], pred.h[1]);
    let (sw, sh) = (pic.sub_w, pic.sub_h);
    let (px, py) = (xp / sw, yp / sh);
    for c in 1..3usize {
        let (cpw, cph) = (pic.u.width, pic.u.height);
        let rows = ch.min(cph.saturating_sub(py));
        let cols = cw.min(cpw.saturating_sub(px));
        let plane = if c == 1 { &mut pic.u } else { &mut pic.v };
        for y in 0..rows {
            let src = &pred.data[c][y * cw..y * cw + cols];
            let base = (py + y) * cpw + px;
            plane.data[base..base + cols].copy_from_slice(src);
        }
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

impl<'a> Dec<'a> {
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
        if info.slice_id[info.index(x, y)] != info.slice_id[info.index(nx, ny)] {
            return false;
        }
        // With tiles, a sample in another tile is unavailable even inside the
        // same slice (H.265 8.4.2). Both cells are picture-absolute here.
        if self.pps.tiles_enabled {
            let wctb = self.sps.pic_width_in_ctbs() as u32;
            let ctb = self.sps.ctb_size() as usize;
            let a = (y / ctb) as u32 * wctb + (x / ctb) as u32;
            let b = (ny / ctb) as u32 * wctb + (nx / ctb) as u32;
            if self.pps.tile_of(wctb, &self.tile_columns, &self.tile_rows, a)
                != self.pps.tile_of(wctb, &self.tile_columns, &self.tile_rows, b)
            {
                return false;
            }
        }
        true
    }

    /// Reads the sample adaptive offset parameters of one coding tree block
    /// (H.265 7.3.8.3).
    fn read_sao(&mut self, addr: usize) -> Result<()> {
        let wctb = self.sps.pic_width_in_ctbs() as usize;
        let base = self.sh.segment_address as usize;
        // Merge flags are only coded when the neighbour exists, belongs to this
        // slice segment and sits in the same tile (7.3.8.3 conditions on
        // CtbAddrInRs and availability, not on the picture row/column index).
        let (here, left_tile, up_tile) = if self.pps.tiles_enabled {
            let wctb32 = self.sps.pic_width_in_ctbs();
            let of = |a: usize| {
                self.pps
                    .tile_of(wctb32, &self.tile_columns, &self.tile_rows, a as u32)
            };
            (
                of(addr),
                if addr > 0 { of(addr - 1) } else { u32::MAX },
                if addr >= wctb { of(addr - wctb) } else { u32::MAX },
            )
        } else {
            (0, 0, 0)
        };
        let left_ok = addr > base && addr % wctb > 0 && left_tile == here;
        let mut merge_left = false;
        let mut merge_up = false;
        if left_ok {
            merge_left = self.bin(SAO_MERGE) != 0;
        }
        let up_ok = addr >= wctb && addr - wctb >= base && up_tile == here;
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
                *m = self.cabac.decode_unary_bypass(c_max)?;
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
            self.last_qpy = self.qg_qp;
            self.qg_x = xq;
            self.qg_y = yq;
            self.cu_qp_delta_coded = false;
            self.qg_qp = self.derive_qp_pred(xq, yq);
            self.first_qp_group = false;
        }
        self.qp_y = self.qg_qp;
        self.chroma_off_cb = 0;
        self.chroma_off_cr = 0;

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
            self.pic.info.set_part_mode(x0, y0, cb, cb, PART_2NX2N);
            self.pic.info.set_pred(x0, y0, cb, cb, PRED_SKIP, log2_cb as u8);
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
            self.pic.info.set_part_mode(x0, y0, cb, cb, part);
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
            self.pic.info.set_qp(x0, y0, cb, cb, self.qp_y as i16);
            return Ok(());
        }

        // PCM samples (H.265 7.3.8.4 / 8.4.4.4): the terminate bin was the
        // pcm_flag; raw samples follow at a byte boundary and the arithmetic
        // coder restarts afterwards.
        let pcm_allowed = part == PART_2NX2N
            && self.sps.pcm_enabled
            && log2_cb >= self.sps.log2_min_pcm_cb
            && log2_cb <= self.sps.log2_min_pcm_cb + self.sps.log2_diff_max_min_pcm_cb;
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
        self.intra_prediction_unit(x0, y0, log2_cb, part)?;
        // The chroma coded block flags are bit masks: 4:2:2 codes two of them.
        // Monochrome slices never code chroma blocks, so their flags start
        // at zero (otherwise transform_unit would treat an empty TU as
        // coded and consume a cu_qp_delta that is not in the stream).
        let (cbf_cb, cbf_cr) = if self.mono_slice() { (0u8, 0u8) } else { (1u8, 1u8) };
        self.transform_tree(x0, y0, x0, y0, log2_cb, 0, 0, cbf_cb, cbf_cr)?;

        self.pic.info.set_pred(x0, y0, cb, cb, self.pred_mode, log2_cb as u8);
        self.pic.info.set_qp(x0, y0, cb, cb, self.qp_y as i16);
        Ok(())
    }

    /// Reads the raw samples of a PCM coding unit after its terminate-bin
    /// pcm_flag (H.265 8.4.4.4): byte alignment, one raw sample per coded
    /// position at the PCM bit depth scaled to the picture bit depth, then
    /// the arithmetic coder restarts at the next byte.
    fn decode_pcm_block(&mut self, x0: usize, y0: usize, log2_cb: u32) -> Result<()> {
        let n = 1usize << log2_cb;
        self.cabac.pcm_align();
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
            let plane = self.pic.plane_mut(c);
            for yy in 0..ch {
                for xx in 0..cw {
                    let v = self.cabac.read_pcm_bits(pcm_bd) as i32;
                    let scaled = if bd >= pcm_bd {
                        v << (bd - pcm_bd)
                    } else {
                        v >> (pcm_bd - bd)
                    };
                    plane.set(cx + xx, cy + yy, scaled.max(0) as u16);
                }
            }
        }
        self.cabac.pcm_restart();
        self.pic.info.set_pcm(x0, y0, n, n);
        Ok(())
    }

    /// Marks a coding unit without a transform tree as a single transform
    /// block, so the deblocking filter sees its edges (H.265 8.7.2.1).
    fn assign_cu_tu(&mut self, x0: usize, y0: usize, cb: usize) {
        self.pic.info.set_tu(x0, y0, cb, cb, self.next_tu);
        self.next_tu += 1;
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
            self.pic.info.intra_luma_at(x0, y0 - 1)
        } else {
            dc
        };
        let cand_left = if x0 > 0
            && self.same_slice(x0, y0, x0 - 1, y0)
            && (ctb_left || x0b != 0)
        {
            self.pic.info.intra_luma_at(x0 - 1, y0)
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
        motion::Ctx {
            store: self.refs,
            info: &self.pic.info,
            lists: self.lists,
            width: self.width(),
            height: self.height(),
            poc: self.pic.poc,
            slice_type: self.sh.slice_type,
            log2_ctb: self.sps.log2_ctb,
            log2_min_tb: self.sps.log2_min_tb,
            ctb_per_row: self.sps.pic_width_in_ctbs() as usize,
            log2_parallel_merge: self.pps.log2_parallel_merge_level,
            temporal_mvp: self.sh.temporal_mvp,
            collocated_from_l0: self.sh.collocated_from_l0,
            num_ref_l0: self.sh.num_ref_idx_l0 as usize,
            num_ref_l1: self.sh.num_ref_idx_l1 as usize,
        }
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
            let list = {
                let ctx = self.inter_ctx();
                motion::merge_list(
                    &ctx,
                    xc,
                    yc,
                    ncs,
                    xp,
                    yp,
                    npbw,
                    npbh,
                    part_idx,
                    self.sh.max_num_merge_cand as usize,
                )
            };
            if trace_bins() {
                eprintln!("-- merge ({},{}) idx {} of {}", xp, yp, idx, list.len());
                for (i, m) in list.iter().enumerate() {
                    eprintln!(
                        "   cand {} mv ({},{})/({},{}) ref ({},{}) used ({},{})",
                        i, m.mv[0][0], m.mv[0][1], m.mv[1][0], m.mv[1][1],
                        m.ref_idx[0], m.ref_idx[1], m.used[0], m.used[1]
                    );
                }
            }
            list.get(idx).copied().unwrap_or_default()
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
                    );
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
        // The prediction buffers are owned by the decoder and reused across
        // prediction units, so they are moved out for the call and put back
        // afterwards (a pointer move, no allocation).
        let mut pred = std::mem::take(&mut self.pred);
        let mut scratch = std::mem::take(&mut self.pred_scratch);
        {
            let ctx = self.inter_ctx();
            // The weight table is borrowed, not cloned: it is the same for
            // every prediction unit of the slice and cloning four vectors
            // per unit was a measurable cost.
            let pw = self.sh.pred_weight.as_ref().unwrap_or(&self.default_weights);
            motion::predict(
                &ctx,
                self.sh.slice_type,
                pw,
                self.sps,
                self.pps,
                xp,
                yp,
                npbw,
                npbh,
                &vi,
                &mut pred,
                &mut scratch,
            );
        }
        write_pred(&mut self.pic, xp, yp, npbw, npbh, &pred);
        if crate::trace::enabled("OC_WATCH") {
            eprintln!(
                "MARK pred ({},{}) {}x{} picptr {:p} val7 {} pred7 {}",
                xp,
                yp,
                npbw,
                npbh,
                self.pic.y.data.as_ptr(),
                self.pic.y.get(xp.min(7), yp),
                pred.data[0][7]
            );
        }
        self.pred = pred;
        self.pred_scratch = scratch;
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

    /// Copies the prediction samples of one unit into the picture.
    fn write_pred(&mut self, xp: usize, yp: usize, npbw: usize, npbh: usize, pred: &motion::Pred) {
        write_pred(&mut self.pic, xp, yp, npbw, npbh, pred);
    }
    fn derive_qp_pred(&self, xq: usize, yq: usize) -> i32 {
        let ctb_mask = (1usize << self.sps.log2_ctb) - 1;
        let avail_a = xq > 0
            && (xq & ctb_mask) != 0
            && self.same_slice(xq, yq, xq - 1, yq);
        let avail_b = yq > 0
            && (yq & ctb_mask) != 0
            && self.same_slice(xq, yq, xq, yq - 1);
        // H.265 8.6.1.2: with wavefront parallel processing the first
        // quantization group of every CTB row predicts from the slice QP, as
        // the row starts before its left neighbour row was decoded.
        if self.pps.entropy_coding_sync_enabled && xq == 0 && (yq & ctb_mask) == 0 {
            return self.slice_qp;
        }
        let pred = if self.first_qp_group || (xq == 0 && yq == 0) {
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
            qp_i.clamp(0, 51)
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
        let (intra_mode, intra_mode_c) = if self.intra_split && trafo_depth == 1 {
            (self.intra_luma[blk_idx], self.intra_chroma)
        } else {
            (self.intra_luma[0], self.intra_chroma)
        };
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
        self.pic.info.set_tu(x0, y0, n, n, self.next_tu);
        self.next_tu += 1;
        self.res_scale_val = [0, 0];
        self.luma_res = None;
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
                false,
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
                    self.residual_block(x0, y0, log2_tb, self.plane_id, scan_l, qp, intra)?;
                }
                self.pic.info.set_cbf(
                    x0,
                    y0,
                    n,
                    n,
                    cbf_luma && self.plane_id == 0,
                    cbf_luma && self.plane_id > 0,
                );
                return Ok(());
            }
            if cbf_luma {
                self.residual_block(x0, y0, log2_tb, 0, scan_l, self.qp_y, intra)?;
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
            self.pic.info.set_cbf(x0, y0, n, n, cbf_luma, cbf_cb != 0 || cbf_cr != 0);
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
                    false,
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
                        false,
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
                    self.residual_block(x, ly, log2_c, c, scan, qp, intra)?;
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
        intra: bool,
    ) -> Result<()> {
        let qp_bd = 6 * (self.bit_depth(cidx) as i32 - 8);
        // H.265 8.6.3: the PPS lists override the SPS ones when present.
        let scaling = if self.sps.scaling_list_enabled {
            let list = self
                .pps
                .scaling_list
                .as_ref()
                .unwrap_or(&self.sps.scaling_list);
            let matrix_id = scaling_matrix_id(cidx, log2_tb, intra);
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
        // The 4:4:4 cross-component modification reads the luma residual
        // saved by the luma block of the same transform unit.
        let luma_res = if cidx != 0 && self.pic.chroma_format_idc == 3 && self.res_scale_val[cidx - 1] != 0 {
            self.luma_res.clone()
        } else {
            None
        };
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
        if cidx == 0 {
            // Only 4:4:4 slices consume the luma residual (cross-component
            // residual modification).  Cloning it for every luma block in
            // the other formats was pure waste.
            if self.pic.chroma_format_idc == 3 {
                self.luma_res = Some((x, y, log2_tb, res.to_vec()));
            }
        } else if self.pic.chroma_format_idc == 3 {
            // H.265 8.6.6: r += (ResScaleVal * rY-scaled) >> 3, scaled
            // from the luma to the chroma bit depth first.
            let scale = self.res_scale_val[cidx - 1];
            if scale != 0 {
                if let Some((lx, ly, ln, lres)) = &luma_res {
                    if *lx == x && *ly == y && *ln == log2_tb {
                        let bd_y = self.sps.bit_depth_luma as i32;
                        for i in 0..res.len() {
                            let ry = (lres[i] << bd) >> bd_y;
                            res[i] += (scale * ry) >> 3;
                        }
                    }
                }
            }
        }
        let (px, py) = (x >> self.pic.shift_x(cidx), y >> self.pic.shift_y(cidx));
        let max = (1i32 << bd) - 1;
        let (pw, ph) = {
            let p = self.pic.plane(cidx);
            (p.width, p.height)
        };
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
                let base = (py + j) * pw + px;
                // Row at a time, so the add runs over a contiguous slice
                // instead of a bounds checked read and write per sample.
                for (dst, s) in plane.data[base..base + n].iter_mut().zip(src) {
                    *dst = (*dst as i32 + *s).clamp(0, max) as u16;
                }
            } else {
                for i in 0..n {
                    if px + i >= pw {
                        break;
                    }
                    let v = plane.get(px + i, py + j) as i32 + src[i];
                    plane.set(px + i, py + j, v.clamp(0, max) as u16);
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
        Ok(())
    }

    #[allow(dead_code)]
    fn unused_part(&self) -> u8 {
        self.part
    }
}
