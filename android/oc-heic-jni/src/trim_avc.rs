//! [`crate::trim`] for H.264.
//!
//! The profiles of cameras have no lossless coding but for macroblocks that are
//! coded as samples (I_PCM), so that is what the new pictures consist of. Numbers
//! of frames count reference pictures (H.264 7.4.3), of which some are gone, so
//! copied slices get new headers. Their data stays as it is.

use std::collections::{BTreeMap, HashSet};

use oc_avc::bitreader::{ebsp_to_rbsp, BitReader};
use oc_avc::decoder::{parse_slice_header, SliceHeader};
use oc_avc::nal::NalHeader;
use oc_avc::param::{ParamSets, Pps, Sps};
use oc_avc::spec_tables::{CABAC_INIT, RANGE_TAB_LPS, TRANS_IDX_LPS, TRANS_IDX_MPS};
use oc_bitstream::nal::split_length_prefixed;
use oc_bitstream::rbsp::rbsp_to_ebsp;
use oc_bitstream::BitWriter;

use crate::trim::{in_order, Edit, Spliced, Track, MAX_PIXELS};

/// The headers for the slices of a sample.
#[derive(Clone, Debug)]
pub struct Headers {
    params: std::sync::Arc<ParamSets>,
    frame_num: u32,
    poc_lsb: u32,
    /// Reference pictures that end with this one, as distances of picture
    /// numbers. `None` where the oldest one ends by itself.
    unmark: Option<Vec<u32>>,
    /// Changes of the two lists of each slice, as distances from one picture
    /// number to the next.
    lists: Vec<[Option<Vec<i32>>; 2]>,
}

impl Headers {
    pub fn apply(&self, sample: &[u8]) -> Result<Vec<u8>, String> {
        let mut out = Vec::with_capacity(sample.len() + 16);
        let mut lists = self.lists.iter();
        for nal in split_length_prefixed(sample, 4) {
            let new;
            let nal = if matches!(nal[0] & 31, 1 | 5) {
                let lists = lists.next().ok_or("slices of a picture changed")?;
                new = self.slice(nal, lists).ok_or("cannot write a slice header")?;
                &new[..]
            } else {
                nal
            };
            out.extend((nal.len() as u32).to_be_bytes());
            out.extend(nal);
        }
        Ok(out)
    }

    fn slice(&self, nal: &[u8], lists: &[Option<Vec<i32>>; 2]) -> Option<Vec<u8>> {
        let rbsp = ebsp_to_rbsp(&nal[1..]);
        let header = NalHeader::parse(nal).ok()?;
        let (slice, sps, pps) = parse_slice_header(&rbsp, header, &self.params).ok()?;
        let mut w = BitWriter::new();
        w.ue(slice.first_mb_in_slice);
        w.ue(slice.slice_type_raw);
        w.ue(slice.pps_id);
        w.u(self.frame_num, sps.log2_max_frame_num_minus4 + 4);
        if nal[0] & 31 == 5 {
            w.ue(slice.idr_pic_id);
        }
        if sps.pic_order_cnt_type == 0 {
            w.u(self.poc_lsb, sps.log2_max_pic_order_cnt_lsb_minus4 + 4);
            if pps.bottom_field_pic_order_in_frame_present_flag {
                w.se(slice.delta_pic_order_cnt_bottom);
            }
        }
        if pps.redundant_pic_cnt_present_flag {
            w.ue(0);
        }
        let inter = slice.slice_type != 2;
        let both = slice.slice_type == 1;
        if both {
            w.flag(slice.direct_spatial_mv_pred_flag);
        }
        if inter {
            w.flag(slice.num_ref_idx_active_override_flag);
            if slice.num_ref_idx_active_override_flag {
                w.ue(slice.num_ref_idx_l0_active_minus1);
                if both {
                    w.ue(slice.num_ref_idx_l1_active_minus1);
                }
            }
            for list in &lists[..1 + both as usize] {
                w.flag(list.is_some());
                for &distance in list.iter().flatten() {
                    // Subtracts for 0 and adds for 1. No distance is a whole turn.
                    w.ue((distance > 0) as u32);
                    w.ue(match distance {
                        0 => sps.max_frame_num() - 1,
                        _ => distance.unsigned_abs() - 1,
                    });
                }
                if list.is_some() {
                    w.ue(3);
                }
            }
        }
        weights(&mut w, &slice, &sps);
        if header.nal_ref_idc != 0 {
            marking(&mut w, nal[0] & 31 == 5, self.unmark.as_deref());
        }
        // From here on, everything stays.
        if pps.entropy_coding_mode_flag && inter {
            w.ue(slice.cabac_init_idc);
        }
        w.se(slice.slice_qp_delta);
        if pps.deblocking_filter_control_present_flag {
            w.ue(slice.disable_deblocking_filter_idc);
            if slice.disable_deblocking_filter_idc != 1 {
                w.se(slice.slice_alpha_c0_offset_div2);
                w.se(slice.slice_beta_offset_div2);
            }
        }
        let bytes = if pps.entropy_coding_mode_flag {
            while w.bit_len() % 8 != 0 {
                w.flag(true); // cabac_alignment_one_bit
            }
            let mut bytes = w.into_bytes();
            bytes.extend(&rbsp[slice.data_bit_pos.div_ceil(8)..]);
            bytes
        } else {
            let end = rbsp.iter().rposition(|&byte| byte != 0)?;
            let end = end * 8 + 7 - rbsp[end].trailing_zeros() as usize;
            let mut reader = BitReader::new(&rbsp);
            reader.set_bit_pos(slice.data_bit_pos);
            let mut left = end.checked_sub(slice.data_bit_pos)?;
            while left > 0 {
                let bits = left.min(24) as u32;
                w.u(reader.u(bits).ok()?, bits);
                left -= bits as usize;
            }
            w.trailing();
            w.into_bytes()
        };
        let mut out = vec![nal[0]];
        out.extend(rbsp_to_ebsp(&bytes));
        Some(out)
    }
}

/// `pred_weight_table` (7.3.3.2), as it was.
fn weights(w: &mut BitWriter, slice: &SliceHeader, sps: &Sps) {
    if !slice.has_pred_weight_l0 {
        return;
    }
    w.ue(slice.luma_log2_weight_denom);
    if sps.chroma_format_idc != 0 {
        w.ue(slice.chroma_log2_weight_denom);
    }
    for weight in slice.pred_weight_l0.iter().chain(&slice.pred_weight_l1) {
        w.flag(weight.luma_flag);
        if weight.luma_flag {
            w.se(weight.luma_weight);
            w.se(weight.luma_offset);
        }
        if sps.chroma_format_idc != 0 {
            w.flag(weight.chroma_flag);
            if weight.chroma_flag {
                for c in 0..2 {
                    w.se(weight.chroma_weight[c]);
                    w.se(weight.chroma_offset[c]);
                }
            }
        }
    }
}

/// `dec_ref_pic_marking` (7.3.3.3).
fn marking(w: &mut BitWriter, idr: bool, unmark: Option<&[u32]>) {
    if idr {
        w.u(0, 2); // no_output_of_prior_pics_flag, long_term_reference_flag
        return;
    }
    w.flag(unmark.is_some());
    if let Some(distances) = unmark {
        for distance in distances {
            w.ue(1);
            w.ue(distance - 1);
        }
        w.ue(0);
    }
}

/// Where a list has no picture.
const NONE: u32 = u32::MAX;

/// A coded picture and what it refers to, by the numbers of samples.
#[derive(Clone, Debug)]
struct Picture {
    index: usize,
    idr: bool,
    /// Its picture parameter set.
    pps: u32,
    reference: bool,
    poc: i32,
    /// The pictures of both lists of each slice, as many as are active.
    lists: Vec<[Vec<u32>; 2]>,
    /// Reference pictures that end with this one, when it says so itself.
    unmark: Option<Vec<usize>>,
}

/// A picture that others can refer to.
#[derive(Clone, Copy, Debug)]
struct Reference {
    index: usize,
    frame_num: u32,
    poc: i32,
}

/// Picture numbers (8.2.4.1), for frames without long-term references.
fn picture_number(reference: &Reference, frame_num: u32, max: u32) -> i32 {
    match reference.frame_num > frame_num {
        true => reference.frame_num as i32 - max as i32,
        false => reference.frame_num as i32,
    }
}

/// The lists before any changes (8.2.4.2).
fn first_lists(references: &[Reference], frame_num: u32, max: u32, poc: i32, both: bool) -> [Vec<usize>; 2] {
    let mut sorted = references.to_vec();
    if !both {
        sorted.sort_by_key(|r| -picture_number(r, frame_num, max));
        return [sorted.iter().map(|r| r.index).collect(), Vec::new()];
    }
    sorted.sort_by_key(|r| -r.poc);
    let (before, mut after): (Vec<_>, Vec<_>) = sorted.into_iter().partition(|r| r.poc < poc);
    after.reverse();
    let indices = |a: &[Reference], b: &[Reference]| a.iter().chain(b).map(|r| r.index).collect::<Vec<_>>();
    let (first, mut second) = (indices(&before, &after), indices(&after, &before));
    if second.len() > 1 && first == second {
        second.swap(0, 1);
    }
    [first, second]
}

/// Reads pictures from an IDR picture on and follows what they do to the
/// reference pictures.
struct Reader {
    params: std::sync::Arc<ParamSets>,
    /// The parameter sets as they are in the file.
    sets: std::sync::Arc<Vec<Vec<u8>>>,
    references: Vec<Reference>,
    /// Of the reference picture before.
    frame_num: u32,
    poc: (i32, i32),
    /// Number of the last IDR picture.
    idr_id: u32,
}

impl Reader {
    fn read(&mut self, index: usize, sample: &[u8], room: &mut usize) -> Option<Picture> {
        *room = room.checked_sub(PICTURE)?;
        let mut picture: Option<Picture> = None;
        let mut first: Option<SliceHeader> = None;
        let mut count = 0;
        for nal in split_length_prefixed(sample, 4) {
            let kind = nal[0] & 31;
            if matches!(kind, 7 | 8) {
                // The same again is common, and anything else is not cut here.
                self.sets.iter().any(|set| set == nal).then_some(())?;
                continue;
            }
            if matches!(kind, 2..=4 | 20 | 21) {
                return None;
            }
            if !matches!(kind, 1 | 5) {
                continue;
            }
            let header = NalHeader::parse(nal).ok()?;
            let (slice, sps, _) = parse_slice_header(&ebsp_to_rbsp(&nal[1..]), header, &self.params).ok()?;
            if sps.pic_order_cnt_type == 1 || slice.delta_pic_order_cnt_bottom != 0 {
                return None;
            }
            let max = sps.max_frame_num();
            let reference = header.nal_ref_idc != 0;
            if first.is_none() {
                let idr = kind == 5;
                if idr {
                    self.references.clear();
                    self.poc = (0, 0);
                    self.idr_id = slice.idr_pic_id;
                    if slice.long_term_reference_flag {
                        return None;
                    }
                } else if slice.frame_num != self.frame_num && slice.frame_num != (self.frame_num + 1) % max {
                    return None;
                }
                let poc = if sps.pic_order_cnt_type == 0 {
                    let (msb, before) = self.poc;
                    let (lsb, half) = (slice.pic_order_cnt_lsb as i32, sps.max_poc_lsb() as i32 / 2);
                    let turn = if lsb < before && before - lsb >= half {
                        2 * half
                    } else if lsb > before && lsb - before > half {
                        -2 * half
                    } else {
                        0
                    };
                    if reference {
                        self.poc = (msb + turn, lsb);
                    }
                    msb + turn + lsb
                } else {
                    // In the order of decoding.
                    index as i32 * 2
                };
                picture = Some(Picture { index, idr, pps: slice.pps_id, reference, poc, lists: Vec::new(), unmark: None });
            }
            let picture = picture.as_mut()?;
            let lists = self.lists(&slice, picture.poc, max)?;
            *room = room.checked_sub(16 + lists[0].len() + lists[1].len())?;
            picture.lists.push(lists);
            count += 1;
            first.get_or_insert(slice);
        }
        let (mut picture, slice) = (picture?, first?);
        if count == 0 || !picture.reference {
            return Some(picture);
        }
        let max = 1u32 << (self.params.sps.values().next()?.log2_max_frame_num_minus4 + 4);
        let limit = self.params.sps.values().next()?.max_num_ref_frames.max(1) as usize;
        if slice.adaptive_ref_pic_marking_mode_flag {
            let mut ended = Vec::new();
            for operation in &slice.mmco {
                if operation.op != 1 {
                    return None;
                }
                let number = slice.frame_num as i32 - operation.diff_of_pic_nums_minus1 as i32 - 1;
                let found = self.references.iter().position(|r| picture_number(r, slice.frame_num, max) == number)?;
                ended.push(self.references.remove(found).index);
            }
            picture.unmark = Some(ended);
        } else if !picture.idr && self.references.len() >= limit {
            // The oldest one makes room (8.2.5.3).
            self.references.remove(0);
        }
        if self.references.len() >= limit {
            return None;
        }
        self.references.push(Reference { index, frame_num: slice.frame_num, poc: picture.poc });
        self.frame_num = slice.frame_num;
        Some(picture)
    }

    /// The active pictures of both lists (8.2.4).
    fn lists(&self, slice: &SliceHeader, poc: i32, max: u32) -> Option<[Vec<u32>; 2]> {
        if slice.slice_type == 2 {
            return Some([Vec::new(), Vec::new()]);
        }
        let both = slice.slice_type == 1;
        let lists = first_lists(&self.references, slice.frame_num, max, poc, both);
        let changes = [&slice.ref_list_mod_l0, &slice.ref_list_mod_l1];
        let active = [slice.num_ref_idx_l0_active_minus1, slice.num_ref_idx_l1_active_minus1].map(|n| n as usize + 1);
        let mut out = [Vec::new(), Vec::new()];
        for (l, list) in lists.into_iter().enumerate().take(1 + both as usize) {
            let mut list: Vec<u32> = list.into_iter().map(|index| index as u32).collect();
            list.resize(active[l], NONE);
            let mut number = slice.frame_num as i32;
            for (at, change) in changes[l].iter().enumerate() {
                let distance = change.abs_diff_pic_num_minus1 as i32 + 1;
                number += match change.idc {
                    0 => -distance,
                    1 => distance,
                    _ => return None,
                };
                number = number.rem_euclid(max as i32);
                let wanted = if number > slice.frame_num as i32 { number - max as i32 } else { number };
                let found = self.references.iter().find(|r| picture_number(r, slice.frame_num, max) == wanted)?.index as u32;
                if at >= active[l] {
                    return None;
                }
                list.insert(at, found);
                let mut place = 0;
                list.retain(|&entry| {
                    place += 1;
                    place - 1 <= at || entry != found
                });
                list.resize(active[l], NONE);
            }
            out[l] = list;
        }
        Some(out)
    }
}

pub fn splice(mut track: Track) -> Option<Spliced> {
    let config = track.entry.avc_c.clone()?;
    let (sps, pps) = parameter_sets(&config)?;
    let mut params = ParamSets::default();
    let parsed = Sps::parse_nal(sps.first()?).ok()?;
    let plain = parsed.frame_mbs_only_flag
        && parsed.chroma_format_idc == 1
        && (parsed.bit_depth_luma, parsed.bit_depth_chroma) == (8, 8)
        && sps.len() == 1
        && parsed.max_num_ref_frames <= 16;
    if !plain {
        return None;
    }
    let sps_id = parsed.sps_id;
    params.sps.insert(sps_id, std::sync::Arc::new(parsed));
    for nal in &pps {
        let pps = Pps::parse_nal(nal).ok()?;
        if pps.sps_id != sps_id || pps.num_slice_groups_minus1 != 0 {
            return None;
        }
        params.pps.insert(pps.pps_id, std::sync::Arc::new(pps));
    }
    // By the levels there are, and what the decoder takes.
    if params.sps[&sps_id].width().checked_mul(params.sps[&sps_id].height())? > MAX_PIXELS || track.samples.len() >= NONE as usize {
        return None;
    }
    let params = std::sync::Arc::new(params);
    let sets = std::sync::Arc::new([sps.clone(), pps.clone()].concat());
    let sps_now = params.sps[&sps_id].clone();

    let count = track.samples.len();
    let first = (0..count).find(|&i| track.keeps(i))?;
    let last = (0..count).rfind(|&i| track.keeps(i))?;
    let mut plan = Plan { room: 8 << 20, order: Vec::new(), edits: BTreeMap::new(), remake: Vec::new(), runs: Vec::new() };
    let start = keyframe_before(&mut track, first)?;
    // Parts from one IDR picture to the next are independent of each other.
    let mut from = start;
    while from <= last {
        let mut next = from + 1;
        while next <= last && !is_idr(&mut track, next)? {
            next += 1;
        }
        let gone = (from..next).any(|i| !track.keeps(i));
        if gone {
            plan.part(&mut track, &params, &sets, from, next.min(last + 1))?;
        } else {
            plan.order.extend(from..next);
        }
        from = next;
    }
    if plan.remake.len().saturating_mul(sps_now.width() * sps_now.height() * 3 / 2) > track.budget {
        return None;
    }
    plan.code(&mut track, &sets, &params)?;
    let samples = plan
        .order
        .iter()
        .map(|&i| {
            let mut sample = track.samples[i].clone();
            let edit = plan.edits.remove(&i);
            sample.sample.sync = i == plan.order[0] || sample.sample.sync && edit.is_none();
            (sample, edit)
        })
        .collect();
    let exact = plan.remake.iter().map(|slot| track.samples[slot.index].shown()).collect();
    Some(Spliced { samples: in_order(samples), exact, entry: track.entry.raw.clone() })
}

/// The sets of an `avcC` record. Only for lengths of four bytes.
fn parameter_sets(config: &[u8]) -> Option<(Vec<Vec<u8>>, Vec<Vec<u8>>)> {
    if config.get(4)? & 3 != 3 {
        return None;
    }
    let mut at = 5;
    let mut read = |mask: u8| {
        let count = config.get(at)? & mask;
        at += 1;
        let mut sets = Vec::new();
        for _ in 0..count {
            let size = u16::from_be_bytes([*config.get(at)?, *config.get(at + 1)?]) as usize;
            sets.push(config.get(at + 2..at + 2 + size).filter(|set| !set.is_empty())?.to_vec());
            at += 2 + size;
        }
        Some(sets)
    };
    Some((read(31)?, read(255)?))
}

fn is_idr(track: &mut Track, index: usize) -> Option<bool> {
    let sample = &track.samples[index];
    if !sample.sample.sync {
        return Some(false);
    }
    track.has_unit(index, |byte| byte & 31 == 5)
}

fn keyframe_before(track: &mut Track, index: usize) -> Option<usize> {
    for i in (0..=index).rev() {
        if is_idr(track, i)? {
            return Some(i);
        }
    }
    None
}

/// The place of a new picture.
#[derive(Clone, Debug)]
struct Slot {
    index: usize,
    pps: u32,
    idr: Option<u32>,
    reference: bool,
    frame_num: u32,
    poc_lsb: u32,
    unmark: Option<Vec<u32>>,
}

/// What a picture and its edit take at least, in the unit of [`Plan::room`].
const PICTURE: usize = 64;

struct Plan {
    /// What all lists of all parts may still take: 8 million numbers of four bytes.
    room: usize,
    /// Samples in the order of decoding.
    order: Vec<usize>,
    edits: BTreeMap<usize, Edit>,
    remake: Vec<Slot>,
    /// Samples to decode, and the order in which they are shown.
    runs: Vec<(Vec<usize>, Vec<usize>)>,
}

impl Plan {
    /// Samples `from..to`, that begin with an IDR picture and of which some are
    /// removed.
    fn part(
        &mut self,
        track: &mut Track,
        params: &std::sync::Arc<ParamSets>,
        sets: &std::sync::Arc<Vec<Vec<u8>>>,
        from: usize,
        to: usize,
    ) -> Option<()> {
        let sps = params.sps.values().next()?.clone();
        let (max, limit) = (sps.max_frame_num(), sps.max_num_ref_frames.max(1) as usize);
        let mut reader = Reader {
            params: params.clone(),
            sets: sets.clone(),
            references: Vec::new(),
            frame_num: 0,
            poc: (0, 0),
            idr_id: 0,
        };
        let mut pictures = Vec::new();
        for index in from..to {
            pictures.push(reader.read(index, &track.read(index)?, &mut self.room)?);
        }
        // Another number than that of the next IDR picture.
        let mut idr_id = reader.idr_id ^ 1;
        if to < track.samples.len() && is_idr(track, to)? {
            reader.read(to, &track.read(to)?, &mut self.room)?;
            idr_id = (0..3).find(|&id| id != reader.idr_id)?;
        }

        let kept: Vec<&Picture> = pictures.iter().filter(|p| track.keeps(p.index)).collect();
        if kept.is_empty() {
            return Some(());
        }
        // The part needs an IDR picture of its own if the one it had is gone.
        let begins = !track.keeps(from);
        let head = kept[0];
        // Those that are shown before the first one as it was cannot be referred to
        // by others.
        let early = |picture: &Picture| begins && picture.poc < head.poc;
        let before: HashSet<usize> = kept.iter().filter(|p| early(p)).map(|p| p.index).collect();
        let mut remade: HashSet<usize> = HashSet::new();
        for picture in &kept {
            let entries = || picture.lists.iter().flatten().flatten();
            let lost = entries().any(|&index| {
                index != NONE && (!track.keeps(index as usize) || before.contains(&(index as usize)))
            });
            // Direct prediction looks at the motion of this one, which a new
            // picture does not have.
            let motion = picture.lists.iter().filter_map(|lists| lists[1].first()).any(|&index| {
                index == NONE || remade.contains(&(index as usize))
            });
            if begins && picture.index == head.index || early(picture) || lost || motion {
                remade.insert(picture.index);
            }
        }
        // A new IDR picture has to be shown first, so new pictures that are shown
        // before it are decoded before it, too.
        let mut order: Vec<&Picture> = Vec::new();
        if begins {
            order.extend(kept.iter().filter(|p| p.poc < head.poc));
            order.sort_by_key(|p| p.poc);
            order.extend(kept.iter().filter(|p| p.poc >= head.poc));
        } else {
            order.extend(&kept);
        }
        let base = if begins { order[0].poc } else { 0 };

        let mut references: Vec<Reference> = Vec::new();
        let mut before: Option<u32> = None;
        let mut last_poc = 0;
        for (place, picture) in order.iter().enumerate() {
            let idr = place == 0;
            let frame_num = before.map_or(0, |n| (n + 1) % max);
            let reference = idr || picture.reference && !early(picture);
            let poc = picture.poc - base;
            // The order count has to be found from its lowest bits.
            if (poc - last_poc).unsigned_abs() >= sps.max_poc_lsb() / 2 && sps.pic_order_cnt_type == 0 {
                return None;
            }
            if idr {
                references.clear();
            }
            let number = |r: &Reference| picture_number(r, frame_num, max);
            let mut lists = Vec::new();
            if !remade.contains(&picture.index) {
                for wanted in &picture.lists {
                    let both = !wanted[1].is_empty();
                    let found = first_lists(&references, frame_num, max, poc, both);
                    let mut changes = [None, None];
                    for l in 0..1 + both as usize {
                        let same = wanted[l].iter().enumerate().all(|(i, &entry)| {
                            entry == NONE && found[l].get(i).is_none() || found[l].get(i).is_some_and(|&index| index as u32 == entry)
                        });
                        if same {
                            continue;
                        }
                        let mut last = frame_num as i32;
                        let mut distances = Vec::new();
                        for &index in wanted[l].iter().take_while(|&&index| index != NONE) {
                            let next = number(references.iter().find(|r| r.index as u32 == index)?);
                            distances.push(next - last);
                            last = next;
                        }
                        self.room = self.room.checked_sub(distances.len())?;
                        changes[l] = Some(distances);
                    }
                    self.room = self.room.checked_sub(16)?;
                    lists.push(changes);
                }
            }
            let mut unmark = None;
            if reference && !idr {
                let mut ended: Vec<usize> = Vec::new();
                let mut said = picture.unmark.is_some();
                if let Some(gone) = &picture.unmark {
                    ended.extend(gone.iter().filter(|index| references.iter().any(|r| r.index == **index)));
                }
                if begins && picture.index == head.index {
                    // Only this one goes on.
                    said = true;
                    ended = references.iter().map(|r| r.index).collect();
                }
                if said {
                    let mut distances = Vec::new();
                    for index in ended {
                        let at = references.iter().position(|r| r.index == index)?;
                        distances.push((frame_num as i32 - number(&references[at])) as u32);
                        references.remove(at);
                    }
                    self.room = self.room.checked_sub(distances.len())?;
                    unmark = Some(distances);
                } else if references.len() >= limit {
                    references.remove(0);
                }
                if references.len() >= limit {
                    return None;
                }
            }
            if reference {
                references.push(Reference { index: picture.index, frame_num, poc });
                before = Some(frame_num);
                last_poc = poc;
            }
            let poc_lsb = poc as u32 & (sps.max_poc_lsb() - 1);
            if remade.contains(&picture.index) {
                let idr = (idr && begins).then_some(idr_id);
                self.remake.push(Slot { index: picture.index, pps: picture.pps, idr, reference, frame_num, poc_lsb, unmark });
            } else if begins || place > 0 {
                let headers = Headers { params: params.clone(), frame_num, poc_lsb, unmark, lists };
                self.edits.insert(picture.index, Edit::Headers(Box::new(headers)));
            }
            self.order.push(picture.index);
        }
        if let Some(end) = pictures.iter().rposition(|p| remade.contains(&p.index)) {
            // The order in which the decoder gives them back.
            let decoded: Vec<usize> = pictures[..=end].iter().map(|p| p.index).collect();
            let mut shown: Vec<&Picture> = pictures[..=end].iter().collect();
            shown.sort_by_key(|p| p.poc);
            self.runs.push((decoded, shown.iter().map(|p| p.index).collect()));
        }
        Some(())
    }

    /// Decodes and codes the pictures that need it.
    fn code(&mut self, track: &mut Track, sets: &[Vec<u8>], params: &ParamSets) -> Option<()> {
        let slots: BTreeMap<usize, &Slot> = self.remake.iter().map(|slot| (slot.index, slot)).collect();
        for (decoded, shown) in &self.runs {
            let mut decoder = oc_avc::Decoder::with_threads(oc_media::default_threads().min(4));
            for set in sets {
                decoder.decode_nal(set).ok()?;
            }
            let mut shown = shown.iter();
            let mut take = |picture: oc_avc::Picture| {
                let index = shown.next()?;
                if let Some(slot) = slots.get(index) {
                    let nal = code_samples(&picture, slot, params)?;
                    let mut data = (nal.len() as u32).to_be_bytes().to_vec();
                    data.extend(nal);
                    self.edits.insert(*index, Edit::Made(data));
                }
                Some(())
            };
            for &index in decoded {
                let data = track.read(index)?;
                for nal in split_length_prefixed(&data, 4) {
                    if let Some(picture) = decoder.decode_nal(nal).ok()? {
                        take(picture)?;
                    }
                }
            }
            for picture in decoder.flush() {
                take(picture.ok()?)?;
            }
        }
        self.remake.iter().all(|slot| matches!(self.edits.get(&slot.index), Some(Edit::Made(_)))).then_some(())
    }
}

/// Arithmetic coding of the few bins between the samples of two macroblocks
/// (9.3.4.2). It begins anew after each of them.
struct Bins {
    low: u32,
    range: u32,
    /// Bits that wait for a carry, and whether the first one of all was left out.
    waiting: u32,
    begun: bool,
    bits: Vec<bool>,
}

impl Bins {
    fn new() -> Bins {
        Bins { low: 0, range: 510, waiting: 0, begun: false, bits: Vec::new() }
    }

    fn put(&mut self, bit: bool) {
        if self.begun {
            self.bits.push(bit);
        }
        self.begun = true;
        self.bits.extend(std::iter::repeat(!bit).take(self.waiting as usize));
        self.waiting = 0;
    }

    fn renew(&mut self) {
        while self.range < 256 {
            if self.low < 256 {
                self.put(false);
            } else if self.low >= 512 {
                self.low -= 512;
                self.put(true);
            } else {
                self.low -= 256;
                self.waiting += 1;
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }

    /// A bin of one, with a context: its state, and the more probable value.
    fn one(&mut self, context: &mut (u8, bool)) {
        let lps = RANGE_TAB_LPS[context.0 as usize][(self.range >> 6 & 3) as usize] as u32;
        self.range -= lps;
        if context.1 {
            context.0 = TRANS_IDX_MPS[context.0 as usize];
        } else {
            self.low += self.range;
            self.range = lps;
            context.1 = context.0 == 0;
            context.0 = TRANS_IDX_LPS[context.0 as usize];
        }
        self.renew();
    }

    fn end(&mut self, bin: bool) {
        self.range -= 2;
        if bin {
            self.low += self.range;
            self.range = 2;
        }
        self.renew();
        if bin {
            self.put(self.low >> 9 & 1 == 1);
            self.bits.extend([self.low >> 8 & 1 == 1, true]);
        }
    }
}

/// A picture of nothing but samples (7.3.5, `I_PCM`), for a picture parameter set
/// of the stream.
fn code_samples(picture: &oc_avc::Picture, slot: &Slot, params: &ParamSets) -> Option<Vec<u8>> {
    let pps = params.pps.get(&slot.pps)?;
    let sps = params.sps.get(&pps.sps_id)?;
    let (w, h) = (sps.width(), sps.height());
    let planes = [&picture.y, &picture.u, &picture.v];
    if (picture.y.width, picture.y.height) != (w, h) || (picture.u.width, picture.v.width) != (w / 2, w / 2) {
        return None;
    }
    let mut bits = BitWriter::new();
    bits.ue(0); // first_mb_in_slice
    bits.ue(7); // slice_type: I, as all others of the picture
    bits.ue(slot.pps);
    bits.u(slot.frame_num, sps.log2_max_frame_num_minus4 + 4);
    if let Some(id) = slot.idr {
        bits.ue(id);
    }
    if sps.pic_order_cnt_type == 0 {
        bits.u(slot.poc_lsb, sps.log2_max_pic_order_cnt_lsb_minus4 + 4);
        if pps.bottom_field_pic_order_in_frame_present_flag {
            bits.se(0); // delta_pic_order_cnt_bottom
        }
    }
    if pps.redundant_pic_cnt_present_flag {
        bits.ue(0);
    }
    if slot.reference {
        marking(&mut bits, slot.idr.is_some(), slot.unmark.as_deref());
    }
    bits.se(0); // slice_qp_delta
    // Without this, the filter leaves samples as they are all the same: their
    // quantiser counts as zero (8.7.2.2).
    if pps.deblocking_filter_control_present_flag {
        bits.ue(1); // disable_deblocking_filter_idc
    }
    // The contexts of mb_type, by how many of the macroblocks at the left and above
    // are there (9.3.1.1).
    let qp = 26 + pps.pic_init_qp_minus26;
    let mut contexts = [3, 4, 5].map(|i| {
        let (m, n) = CABAC_INIT[i][0];
        let state = ((m as i32 * qp.clamp(0, 51)) >> 4) + n as i32;
        let state = state.clamp(1, 126);
        if state <= 63 { (63 - state as u8, false) } else { (state as u8 - 64, true) }
    });
    let mut bins = Bins::new();
    if pps.entropy_coding_mode_flag {
        while bits.bit_len() % 8 != 0 {
            bits.flag(true); // cabac_alignment_one_bit
        }
    }
    let mut out = Vec::with_capacity(w * h * 3 / 2 + w * h / 64);
    for my in 0..h / 16 {
        for mx in 0..w / 16 {
            if pps.entropy_coding_mode_flag {
                if mx + my > 0 {
                    bins.end(false); // end_of_slice_flag
                }
                bins.one(&mut contexts[(mx > 0) as usize + (my > 0) as usize]);
                bins.end(true); // I_PCM
                std::mem::replace(&mut bins, Bins::new()).bits.into_iter().for_each(|bit| bits.flag(bit));
            } else {
                bits.ue(25); // mb_type
            }
            // Zeros up to a whole byte before the samples.
            while bits.bit_len() % 8 != 0 {
                bits.flag(false);
            }
            out.extend(std::mem::replace(&mut bits, BitWriter::new()).into_bytes());
            for (c, plane) in planes.iter().enumerate() {
                let n = if c == 0 { 16 } else { 8 };
                for y in my * n..(my + 1) * n {
                    out.extend_from_slice(&plane.data[y * plane.width + mx * n..][..n]);
                }
            }
        }
    }
    if pps.entropy_coding_mode_flag {
        // The last bit is the one that ends the data.
        bins.end(true);
        bins.bits.into_iter().for_each(|bit| bits.flag(bit));
        while bits.bit_len() % 8 != 0 {
            bits.flag(false);
        }
        out.extend(bits.into_bytes());
    } else {
        out.push(0x80); // rbsp_trailing_bits
    }
    let kind = match (slot.idr, slot.reference) {
        (Some(_), _) => 0x65,
        (None, true) => 0x41,
        (None, false) => 0x01,
    };
    Some([vec![kind], rbsp_to_ebsp(&out)].concat())
}
