//! [`crate::trim`] for HEVC.
//!
//! Order counts and the sets of reference pictures (H.265 8.3.1 and 8.3.2) are
//! relative, so copied slices stay as they are. The first picture becomes a clean
//! random access picture with the order count that it had.

use std::collections::{BTreeMap, HashSet, VecDeque};

use oc_bitstream::nal::split_length_prefixed;
use oc_bitstream::BitWriter;
use oc_hevc::bitreader::BitReader;
use oc_hevc::param::{parse_st_ref_pic_set, Pps, Sps};
use oc_hevc::slice::SliceType;
use oc_hevc::slice_header::SliceHeader;
use oc_hevc::{DecodedFrame, Decoder, Stored};
use oc_hevc_enc::{Place, Samples, SpliceEncoder};

use crate::export::Source;
use crate::trim::{in_order, Edit, Spliced, Track, MAX_PIXELS};

const CRA: u8 = 21;

/// What is different in the slices of a picture that is copied.
#[derive(Clone, Debug)]
pub struct Slices {
    /// Another type of the unit.
    kind: Option<u8>,
    /// Reference pictures that are gone, by the distance of their order count.
    /// Slices must not name them, also when they do not use them.
    gone: Vec<i32>,
    sets: std::sync::Arc<(BTreeMap<u32, Sps>, BTreeMap<u32, Pps>)>,
}

impl Slices {
    pub fn apply(&self, sample: &[u8]) -> Option<Vec<u8>> {
        let mut out = Vec::with_capacity(sample.len() + 16);
        for nal in split_length_prefixed(sample, 4) {
            let mut nal = nal.to_vec();
            if nal[0] >> 1 & 63 < 32 {
                if !self.gone.is_empty() {
                    nal = self.slice(&nal)?;
                }
                if let Some(kind) = self.kind {
                    nal[0] = nal[0] & 0x81 | kind << 1;
                }
            }
            out.extend((nal.len() as u32).to_be_bytes());
            out.extend(nal);
        }
        Some(out)
    }

    /// A slice whose header has the other reference pictures only. The data begins
    /// at a whole byte, so it stays (7.3.6.1).
    fn slice(&self, nal: &[u8]) -> Option<Vec<u8>> {
        let rbsp = oc_hevc::bitreader::ebsp_to_rbsp(nal);
        let kind = nal[0] >> 1 & 63;
        let mut r = BitReader::new(&rbsp);
        r.skip(16).ok()?;
        let whole = r.flag().ok()?;
        if (16..=23).contains(&kind) {
            r.skip(1).ok()?;
        }
        let pps = self.sets.1.get(&r.ue().ok()?)?;
        let sps = self.sets.0.get(&pps.sps_id)?;
        let blocks = sps.pic_width_in_ctbs() * sps.pic_height_in_ctbs();
        let bits = |count: u32| 32 - count.max(1).wrapping_sub(1).leading_zeros();
        if !whole {
            let dependent = pps.dependent_slice_segments_enabled && r.flag().ok()?;
            if dependent {
                return Some(nal.to_vec());
            }
            r.skip(bits(blocks)).ok()?;
        }
        r.skip(pps.num_extra_slice_header_bits as u32).ok()?;
        r.ue().ok()?;
        r.skip(pps.output_flag_present as u32 + sps.log2_max_poc_lsb).ok()?;
        let start = r.bit_pos();
        let sets = sps.num_short_term_ref_pic_sets;
        let set = if r.flag().ok()? {
            let index = if sets > 1 { r.u(bits(sets)).ok()? } else { 0 };
            sps.st_rps.get(index as usize)?.clone()
        } else {
            parse_st_ref_pic_set(&mut r, sets as usize, sets, sps.log2_max_poc_lsb, &sps.st_rps).ok()?
        };
        let end = r.bit_pos();
        let mut w = BitWriter::new();
        let copy = |w: &mut BitWriter, from: usize, to: usize| {
            let mut r = BitReader::new(&rbsp);
            r.set_bit_pos(from);
            for _ in from..to {
                w.flag(r.flag().ok()?);
            }
            Some(())
        };
        copy(&mut w, 0, start)?;
        w.flag(false); // short_term_ref_pic_set_sps_flag
        if sets > 0 {
            w.flag(false); // inter_ref_pic_set_prediction_flag
        }
        let left = |distances: &[i32], used: &[bool], sign: i32| -> Vec<(i32, bool)> {
            let all = distances.iter().copied().zip(used.iter().copied());
            all.filter(|(distance, _)| !self.gone.contains(&(sign * distance))).collect()
        };
        let sides = [left(&set.delta_poc_s0, &set.used_s0, -1), left(&set.delta_poc_s1, &set.used_s1, 1)];
        w.ue(sides[0].len() as u32);
        w.ue(sides[1].len() as u32);
        for side in sides {
            let mut last = 0;
            for (distance, used) in side {
                w.ue(u32::try_from(distance - last - 1).ok()?);
                w.flag(used);
                last = distance;
            }
        }
        let header = SliceHeader::parse_rbsp(&rbsp, sps, pps, blocks).ok()?;
        // Up to the bit before the data that fills the last byte (7.3.2.10).
        let data = header.header_byte_offset;
        let last = rbsp.get(..data)?.last()?;
        copy(&mut w, end, data * 8 - 1 - last.trailing_zeros() as usize)?;
        w.trailing();
        let mut out = w.into_bytes();
        out.extend(rbsp.get(data..)?);
        Some(oc_bitstream::rbsp::rbsp_to_ebsp(&out))
    }
}

/// What a picture says about others.
#[derive(Clone, Debug)]
struct Picture {
    index: usize,
    kind: u8,
    temporal_id: u8,
    poc: i32,
    /// Counts keyframes from which order counts begin anew.
    group: usize,
    /// Pictures to predict from, and those to keep for later ones.
    used: Vec<i32>,
    held: Vec<i32>,
    /// Pictures whose motion is looked at.
    motion: Vec<i32>,
    shown: bool,
}

impl Picture {
    fn is_irap(&self) -> bool {
        (16..=23).contains(&self.kind)
    }

    /// Whether other pictures of its layer can refer to it (table 7-1).
    fn is_reference(&self) -> bool {
        self.kind >= 16 || self.kind & 1 == 1
    }
}

struct Sets {
    sps: BTreeMap<u32, Sps>,
    pps: BTreeMap<u32, Pps>,
    raw: Vec<Vec<u8>>,
}

impl Sets {
    /// `None` if it changes one that is there.
    fn add(&mut self, nal: &[u8]) -> Option<()> {
        match nal.first()? >> 1 & 63 {
            32..=34 if self.raw.iter().any(|known| known == nal) => return Some(()),
            33 => {
                let sps = Sps::parse_nal(nal).ok()?;
                if self.sps.insert(sps.id, sps).is_some() {
                    return None;
                }
            }
            34 => {
                let pps = Pps::parse_nal(nal).ok()?;
                if self.pps.insert(pps.id, pps).is_some() {
                    return None;
                }
            }
            32 => {}
            _ => return Some(()),
        }
        // More than there are numbers for.
        if self.raw.len() == 16 + 16 + 64 {
            return None;
        }
        self.raw.push(nal.to_vec());
        Some(())
    }
}

/// Reads the headers of pictures one after the other.
struct Headers {
    sets: Sets,
    /// Order count of the last picture that counts for the next one.
    before: i32,
    group: usize,
    /// What all pictures that are looked at may still take: 8 million numbers of
    /// four bytes.
    room: usize,
}

impl Headers {
    fn read(&mut self, index: usize, sample: &[u8]) -> Option<Picture> {
        let mut picture: Option<Picture> = None;
        for nal in split_length_prefixed(sample, 4) {
            let kind = nal[0] >> 1 & 63;
            if kind >= 32 {
                self.sets.add(nal)?;
                continue;
            }
            // Parts of a base layer picture only.
            if nal.len() < 3 || nal[0] & 1 != 0 || nal[1] >> 3 != 0 {
                return None;
            }
            // The header fits into this.
            let start = &nal[..nal.len().min(1024)];
            let mut reader = BitReader::new(&start[2..]);
            reader.skip(1).ok()?;
            if (16..=23).contains(&kind) {
                reader.skip(1).ok()?;
            }
            let pps = self.sets.pps.get(&reader.ue().ok()?)?;
            let sps = self.sets.sps.get(&pps.sps_id)?;
            let blocks = sps.pic_width_in_ctbs() * sps.pic_height_in_ctbs();
            // Entry points can take more than that, and are not needed.
            let header = SliceHeader::parse(start, sps, pps, blocks)
                .or_else(|_| SliceHeader::parse(nal, sps, pps, blocks))
                .ok()?;
            if header.dependent {
                picture.as_ref()?;
                continue;
            }
            if !header.long_term_refs.is_empty() || header.colour_plane_id != 0 {
                return None;
            }
            if picture.is_none() {
                self.group += (16..=20).contains(&kind) as usize;
                let poc = if matches!(kind, 19 | 20) {
                    0
                } else {
                    let range = 1i32 << sps.log2_max_poc_lsb;
                    let (low, high) = (self.before & (range - 1), self.before & !(range - 1));
                    let lsb = header.poc_lsb as i32;
                    let turn = if lsb < low && low - lsb >= range / 2 {
                        range
                    } else if lsb > low && lsb - low > range / 2 {
                        -range
                    } else {
                        0
                    };
                    high + turn + lsb
                };
                let temporal_id = (nal[1] & 7).checked_sub(1)?;
                if temporal_id == 0 && !(6..=9).contains(&kind) && (kind >= 16 || kind & 1 == 1) {
                    self.before = poc;
                }
                let mut new = Picture {
                    index,
                    kind,
                    temporal_id,
                    poc,
                    group: self.group,
                    used: Vec::new(),
                    held: Vec::new(),
                    motion: Vec::new(),
                    shown: header.pic_output_flag,
                };
                if let Some(set) = &header.short_term_rps {
                    let earlier = set.delta_poc_s0.iter().map(|d| poc - d).zip(&set.used_s0);
                    let later = set.delta_poc_s1.iter().map(|d| poc + d).zip(&set.used_s1);
                    for (poc, used) in earlier.chain(later) {
                        new.held.push(poc);
                        if *used {
                            new.used.push(poc);
                        }
                    }
                }
                // With its copies and its edit.
                self.room = self.room.checked_sub(128 + 3 * (new.used.len() + new.held.len()))?;
                picture = Some(new);
            }
            let picture = picture.as_mut()?;
            if header.slice_type != SliceType::I && header.temporal_mvp {
                let other = collocated(&header, picture)?;
                if !picture.motion.contains(&other) {
                    picture.motion.push(other);
                }
            }
        }
        picture
    }
}

/// The picture whose motion a slice looks at (8.3.4 and 8.3.5).
fn collocated(header: &SliceHeader, picture: &Picture) -> Option<i32> {
    let poc = picture.poc;
    let (mut before, mut after): (Vec<i32>, Vec<i32>) = picture.used.iter().partition(|&&other| other < poc);
    let (active, changes) = if header.collocated_from_l0 {
        before.append(&mut after);
        (header.num_ref_idx_l0, &header.list_modification_l0)
    } else {
        after.append(&mut before);
        before = after;
        (header.num_ref_idx_l1, &header.list_modification_l1)
    };
    let at = header.collocated_ref_idx as usize;
    if before.is_empty() || at >= active as usize {
        return None;
    }
    let place = match changes.is_empty() {
        true => at % before.len(),
        false => *changes.get(at)? as usize,
    };
    before.get(place).copied()
}

pub fn splice(mut track: Track) -> Option<Spliced> {
    let config = track.entry.hvc_c.clone()?;
    if config.length_size_minus_one != 3 {
        return None;
    }
    let mut sets = Sets { sps: BTreeMap::new(), pps: BTreeMap::new(), raw: Vec::new() };
    for nal in config.arrays.iter().flat_map(|(_, _, units)| units) {
        sets.add(nal)?;
    }
    let count = track.samples.len();
    let first = (0..count).find(|&i| track.keeps(i))?;
    let last = (0..count).rfind(|&i| track.keeps(i))?;
    let mut headers = Headers { sets, before: 0, group: 0, room: 8 << 20 };
    let mut plan = Plan { first, head: Vec::new(), scanned: Vec::new(), remake: Vec::new(), renamed: Vec::new(), unnamed: Vec::new(), runs: Vec::new() };

    // From where the first picture can be decoded, to where pictures do not
    // depend any more on what comes before.
    let start = decodable_from(&mut track, first)?;
    // The other end, where pictures are gone that others could refer to, can be
    // near as well.
    let gone = (first..last).find(|&i| !track.keeps(i) && track.samples[i].shown() >= track.to);
    let end = match gone {
        Some(gone) => Some(decodable_from(&mut track, gone)?),
        None => None,
    };
    let next = plan.scan(&mut track, &mut headers, start, last, end)?;
    plan.head = std::mem::take(&mut plan.scanned);
    if let Some(end) = end.filter(|&end| end >= next && next <= last) {
        plan.scan(&mut track, &mut headers, end, last, Some(end))?;
    }

    let free = (0..64).rev().find(|id| !headers.sets.pps.contains_key(id))?;
    let sps = headers.sets.sps.values().next().filter(|_| headers.sets.sps.len() == 1)?;
    if sps.width as usize * sps.height as usize > MAX_PIXELS {
        return None;
    }
    let sets = &headers.sets.raw;
    let sets_of_slices = std::sync::Arc::new((headers.sets.sps.clone(), headers.sets.pps.clone()));
    let mut changed: BTreeMap<usize, (Option<u8>, Vec<i32>)> = BTreeMap::new();
    for (index, kind) in &plan.renamed {
        changed.entry(*index).or_default().0 = Some(*kind);
    }
    for (index, gone) in &plan.unnamed {
        changed.entry(*index).or_default().1 = gone.clone();
    }
    let slices = |(kind, gone)| Edit::Slices(Box::new(Slices { kind, gone, sets: sets_of_slices.clone() }));
    let mut encoder = SpliceEncoder::new(sps, free, None, 0).ok()?;
    let mut made: BTreeMap<usize, Edit> = changed.into_iter().map(|(index, change)| (index, slices(change))).collect();
    let mut exact: Vec<i64> = plan.remake.iter().map(|picture| track.samples[picture.index].shown()).collect();
    let mut order: Vec<usize> = (first..=last).filter(|&i| track.keeps(i)).collect();
    if plan.code(&mut track, sets, &mut encoder, &mut made).is_none() {
        // Too large. Only those before the next keyframe are different then.
        if (track.cancelled)() || sps.max_dec_pic_buffering.last().is_some_and(|&most| most < 1) {
            return None;
        }
        encoder = SpliceEncoder::new(sps, free, Some(FINE_QP), 0).ok()?;
        made.clear();
        // Pictures at the end that need it would have to be without loss.
        if plan.remake.iter().any(|picture| !plan.head.iter().any(|other| other.index == picture.index)) {
            return None;
        }
        let soft = soften(&mut track, sets, &mut encoder, &plan.head, first, &mut made)?;
        order.retain(|index| !made.contains_key(index));
        // What comes from the keyframe on is as it was.
        exact = order.iter().take(8).map(|&index| track.samples[index].shown()).collect();
        order.splice(0..0, soft);
    }
    let set = encoder.parameter_set();
    let samples: Vec<(Source, Option<Edit>)> = order
        .iter()
        .map(|&i| {
            let mut sample = track.samples[i].clone();
            let edit = made.remove(&i);
            sample.sample.sync = i == order[0] || sample.sample.sync && !matches!(edit, Some(Edit::Made(_)));
            (sample, edit)
        })
        .collect();
    let mut config = config;
    match config.arrays.iter_mut().find(|(kind, _, _)| *kind == 34) {
        Some((_, _, units)) => units.push(set),
        None => config.arrays.push((34, true, vec![set])),
    }
    Some(Spliced { samples: in_order(samples), exact, entry: entry_with(&track.entry.raw, &config.to_bytes())? })
}

/// The sample entry with another configuration. Dolby Vision needs its data for
/// every picture, which the new ones do not have; without its box the video is
/// what its base layer is.
fn entry_with(raw: &[u8], config: &[u8]) -> Option<Vec<u8>> {
    let mut out = raw.get(..86)?.to_vec();
    let mut rest = &raw[86..];
    while rest.len() >= 8 {
        let size = u32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]) as usize;
        let child = rest.get(..size).filter(|_| size >= 8)?;
        match &child[4..8] {
            b"hvcC" => {
                out.extend((config.len() as u32 + 8).to_be_bytes());
                out.extend(b"hvcC");
                out.extend(config);
            }
            b"dvcC" | b"dvvC" => {}
            _ => out.extend(child),
        }
        rest = &rest[size..];
    }
    let size = out.len() as u32;
    out[..4].copy_from_slice(&size.to_be_bytes());
    Some(out)
}

fn is_keyframe(track: &mut Track, index: usize) -> Option<bool> {
    match track.samples[index].sample.sync {
        true => track.has_unit(index, |byte| (16..=23).contains(&(byte >> 1 & 63))),
        false => Some(false),
    }
}

fn keyframe_before(track: &mut Track, index: usize) -> Option<usize> {
    for i in (0..=index).rev() {
        if is_keyframe(track, i)? {
            return Some(i);
        }
    }
    None
}

/// A keyframe from which on the pictures around a sample can be decoded. Those
/// that are shown before a keyframe, but come after it, need the one before, too.
fn decodable_from(track: &mut Track, index: usize) -> Option<usize> {
    let key = keyframe_before(track, index)?;
    let shown = track.samples[key].shown();
    // There are no more than this in between.
    let mut leading = (key + 1..track.samples.len().min(key + 33)).filter(|&i| track.samples[i].shown() < shown);
    if key > 0 && leading.any(|i| track.keeps(i)) {
        return keyframe_before(track, key - 1);
    }
    Some(key)
}

struct Plan {
    first: usize,
    /// The pictures around the first one, up to those after the next keyframe.
    head: Vec<Picture>,
    /// All that the last look at the stream was at.
    scanned: Vec<Picture>,
    /// Pictures to code once more.
    remake: Vec<Picture>,
    /// Copied pictures with another type.
    renamed: Vec<(usize, u8)>,
    /// Copied pictures that name others which are gone, with their distances.
    unnamed: Vec<(usize, Vec<i32>)>,
    /// Parts of the stream to decode, for the pictures in them.
    runs: Vec<Vec<Picture>>,
}

impl Plan {
    /// Looks at the pictures from the keyframe `start` on, up to one from which on
    /// all can stay, but not if a look from the keyframe `end` on is needed and that
    /// is not later. Returns the sample after that.
    fn scan(
        &mut self,
        track: &mut Track,
        headers: &mut Headers,
        start: usize,
        last: usize,
        end: Option<usize>,
    ) -> Option<usize> {
        let mut there: HashSet<i32> = HashSet::new();
        let mut remade: HashSet<i32> = HashSet::new();
        let mut dropped: HashSet<i32> = HashSet::new();
        let mut run: Vec<Picture> = Vec::new();
        // Order count of the new first picture, and whether others than those
        // shown before it have followed.
        let mut head: Option<i32> = None;
        let mut trailing = false;
        // The last keyframe after the start, and what it can be relied on for.
        let mut keyframe: Option<i32> = None;
        headers.before = 0;
        let mut index = start;
        while index <= last {
            let picture = headers.read(index, &track.read(index)?)?;
            if index == start && !picture.is_irap() {
                return None;
            }
            if picture.is_irap() && index > start {
                keyframe = Some(picture.poc);
                if picture.kind != CRA {
                    // Nothing before it is used any more.
                    there.clear();
                    remade.clear();
                    dropped.clear();
                    head = None;
                }
            }
            // After a keyframe and the pictures shown before it, all others only
            // use what comes after the keyframe.
            let settled = keyframe.is_some_and(|poc| picture.poc > poc);
            if settled && index > self.first && end.map_or(true, |end| end >= index) {
                self.scanned = run.clone();
                self.end_run(run);
                return Some(index);
            }
            let keep = track.keeps(index);
            run.push(picture.clone());
            index += 1;
            if !keep {
                there.remove(&picture.poc);
                dropped.insert(picture.poc);
                continue;
            }
            if !picture.shown {
                return None;
            }
            let is_first = picture.index == self.first;
            // These depend on what comes before the place where this look begins, and
            // which is not different.
            if matches!(picture.kind, 8 | 9) && keyframe.is_none() && start > self.first {
                there.insert(picture.poc);
                continue;
            }
            let missing = picture.used.iter().any(|poc| !there.contains(poc));
            let motion = picture.motion.iter().any(|poc| remade.contains(poc) || !there.contains(poc));
            // Others may not use pictures that are shown before the first one.
            let early = head.is_some_and(|head| picture.poc > head && picture.used.iter().any(|&poc| poc < head));
            there.insert(picture.poc);
            if is_first && !picture.is_irap() || missing || motion || early {
                remade.insert(picture.poc);
                self.remake.push(picture.clone());
            } else {
                remade.remove(&picture.poc);
                // Before the place where a later look begins, there are pictures that
                // it does not know.
                let is_gone = |poc: &&i32| match start > self.first {
                    true => dropped.contains(poc),
                    false => !there.contains(poc),
                };
                let gone: Vec<i32> = picture.held.iter().filter(is_gone).map(|poc| poc - picture.poc).collect();
                if !gone.is_empty() {
                    self.unnamed.push((picture.index, gone));
                }
            }
            if is_first {
                head = Some(picture.poc);
            } else if let Some(head) = head {
                // Pictures that are shown before the first one have a type of
                // their own, and come before all others (8.1.3, 7.4.2.2).
                if picture.poc < head && keyframe.is_none() {
                    if trailing {
                        return None;
                    }
                    self.renamed.push((picture.index, 6 + picture.is_reference() as u8));
                } else {
                    trailing = true;
                }
            }
        }
        self.scanned = run.clone();
        self.end_run(run);
        Some(index)
    }

    fn end_run(&mut self, mut run: Vec<Picture>) {
        // What follows the last picture that is needed does not have to be decoded,
        // but for the decoder to give that one back.
        let needed: HashSet<usize> = self.remake.iter().map(|picture| picture.index).collect();
        if let Some(last) = run.iter().rposition(|picture| needed.contains(&picture.index)) {
            run.truncate(last + 1);
            self.runs.push(run);
        }
    }

    /// Decodes and codes the pictures that need it, without loss.
    fn code(
        &self,
        track: &mut Track,
        sets: &[Vec<u8>],
        encoder: &mut SpliceEncoder,
        made: &mut BTreeMap<usize, Edit>,
    ) -> Option<()> {
        let renamed: BTreeMap<usize, u8> = self.renamed.iter().copied().collect();
        let (from, to, budget, samples) = (track.from, track.to, track.budget, track.samples);
        let mut bytes = 0;
        let mut last_group = usize::MAX;
        for run in &self.runs {
            let inside: HashSet<usize> = run.iter().map(|picture| picture.index).collect();
            let kept: HashSet<(usize, i32)> = run
                .iter()
                .filter(|other| (from..to).contains(&samples[other.index].shown()))
                .map(|other| (other.group, other.poc))
                .collect();
            let head = run.iter().find(|other| other.index == self.first).map_or((0, i32::MIN), |other| (other.group, other.poc));
            let mut queue: VecDeque<&Picture> = self.remake.iter().filter(|p| inside.contains(&p.index)).collect();
            let wanted: HashSet<usize> = queue.iter().map(|picture| picture.index).collect();
            let mut ready: BTreeMap<usize, DecodedFrame> = BTreeMap::new();
            decode(track, sets, run, &mut |index, frame| {
                if wanted.contains(&index) {
                    // Pictures wait here for others that were coded before them.
                    if ready.len() > 16 {
                        return None;
                    }
                    ready.insert(index, frame);
                }
                while let Some(frame) = queue.front().and_then(|picture| ready.remove(&picture.index)) {
                    let picture = queue.pop_front()?;
                    let is_first = picture.index == self.first;
                    let keep: Vec<i32> = picture
                        .held
                        .iter()
                        .copied()
                        .filter(|poc| !is_first && kept.contains(&(picture.group, *poc)))
                        .filter(|poc| picture.group != head.0 || *poc >= head.1 || picture.poc < head.1)
                        .collect();
                    let place = Place {
                        nal_type: match renamed.get(&picture.index) {
                            _ if is_first => CRA,
                            Some(kind) => *kind,
                            None => picture.is_reference() as u8,
                        },
                        temporal_id: if is_first { 0 } else { picture.temporal_id },
                        poc: picture.poc,
                        keep: &keep,
                        predict: !is_first && picture.group == last_group,
                    };
                    last_group = picture.group;
                    let data = code_one(encoder, &frame, place)?;
                    bytes += data.len();
                    if bytes > budget {
                        return None;
                    }
                    made.insert(picture.index, Edit::Made(data));
                }
                Some(())
            })?;
            if !queue.is_empty() {
                return None;
            }
        }
        Some(())
    }
}

fn code_one(encoder: &mut SpliceEncoder, frame: &DecodedFrame, place: Place) -> Option<Vec<u8>> {
    let nal = match [0, 1, 2].map(|c| frame.samples(c)) {
        [Stored::Bytes(y), Stored::Bytes(u), Stored::Bytes(v)] => encoder.encode(Samples::Bytes([y, u, v]), place),
        [Stored::Words(y), Stored::Words(u), Stored::Words(v)] => encoder.encode(Samples::Words([y, u, v]), place),
        _ => return None,
    };
    let nal = nal.ok()?;
    let mut data = (nal.len() as u32).to_be_bytes().to_vec();
    data.extend(nal);
    Some(data)
}

/// Decodes pictures that follow each other from a keyframe on. `take` receives the
/// numbers of their samples with them, in the order in which they are shown.
fn decode(
    track: &mut Track,
    sets: &[Vec<u8>],
    run: &[Picture],
    take: &mut dyn FnMut(usize, DecodedFrame) -> Option<()>,
) -> Option<()> {
    // By order count, and in groups that begin where counting does.
    let mut order: Vec<(usize, i32, usize)> = Vec::new();
    let mut keyframes = 0;
    for picture in run {
        keyframes += picture.is_irap() as usize;
        // The decoder leaves out those that depend on pictures before the first.
        let lost = matches!(picture.kind, 8 | 9) && keyframes == 1;
        if picture.shown && !lost {
            order.push((picture.group, picture.poc, picture.index));
        }
    }
    order.sort_unstable();
    let mut order = order.into_iter();
    let mut give = |frame: DecodedFrame| {
        let (_, poc, index) = order.next()?;
        if frame.poc() != poc {
            return None;
        }
        take(index, frame)
    };
    let mut decoder = Decoder::with_threads(oc_media::default_threads().min(4));
    for set in sets {
        decoder.decode_frame(set).ok()?;
    }
    for picture in run {
        let sample = track.read(picture.index)?;
        for nal in split_length_prefixed(&sample, 4) {
            if let Some(frame) = decoder.decode_frame(nal).ok()? {
                give(frame)?;
            }
        }
    }
    let mut rest = decoder.flush();
    while let Some(frame) = rest.next_frame() {
        give(frame.ok()?)?;
    }
    Some(())
}

/// Quality of pictures that are coded with loss, in place of so many without that
/// they would take too much.
const FINE_QP: i32 = 18;

/// The pictures from the first one up to a keyframe, coded once more with a small
/// loss and in the order in which they are shown. Returns their samples in that
/// order.
fn soften(
    track: &mut Track,
    sets: &[Vec<u8>],
    encoder: &mut SpliceEncoder,
    run: &[Picture],
    first: usize,
    made: &mut BTreeMap<usize, Edit>,
) -> Option<Vec<usize>> {
    let (from, to, budget, samples) = (track.from, track.to, track.budget, track.samples);
    let key = run.iter().rposition(|picture| picture.is_irap()).filter(|&at| run[at].index > first)?;
    // Without the keyframe, but with those that are shown before it.
    let mut pictures: HashSet<usize> = run[..key].iter().map(|p| p.index).collect();
    if run[key].kind == CRA {
        pictures.extend(run[key + 1..].iter().filter(|p| p.poc < run[key].poc).map(|p| p.index));
    }
    pictures.retain(|&index| index >= first && (from..to).contains(&samples[index].shown()));
    let pocs: BTreeMap<usize, i32> = run.iter().map(|picture| (picture.index, picture.poc)).collect();
    let mut order = Vec::new();
    let mut before: Option<i32> = None;
    let mut bytes = 0;
    decode(track, sets, run, &mut |index, frame| {
        if !pictures.contains(&index) {
            return Some(());
        }
        let poc = pocs[&index];
        let place = Place {
            nal_type: if before.is_some() { 1 } else { CRA },
            temporal_id: 0,
            poc,
            keep: before.as_slice(),
            predict: true,
        };
        let data = code_one(encoder, &frame, place)?;
        bytes += data.len();
        if bytes > budget {
            return None;
        }
        before = Some(poc);
        order.push(index);
        made.insert(index, Edit::Made(data));
        Some(())
    })?;
    (order.len() == pictures.len()).then_some(order)
}
