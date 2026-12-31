//! [`crate::trim`] for HEVC.
//!
//! Order counts and the sets of reference pictures (H.265 8.3.1 and 8.3.2) are
//! relative, so copied slices stay as they are. The first picture becomes a clean
//! random access picture with the order count that it had.

use std::collections::{BTreeMap, HashSet, VecDeque};

use oc_bitstream::nal::split_length_prefixed;
use oc_hevc::param::{Pps, Sps};
use oc_hevc::slice::SliceType;
use oc_hevc::slice_header::SliceHeader;
use oc_hevc::{DecodedFrame, Decoder, Stored};
use oc_hevc_enc::{Place, Samples, SpliceEncoder};

use crate::export::Source;
use crate::trim::{in_order, Edit, Spliced, Track};

const CRA: u8 = 21;

pub fn with_kind(mut sample: Vec<u8>, kind: u8) -> Vec<u8> {
    // Four bytes of length; others are not cut here.
    let mut at = 0;
    while let Some(size) = sample.get(at..at + 4).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize) {
        if let Some(byte) = sample.get_mut(at + 4) {
            if *byte >> 1 & 63 < 32 {
                *byte = *byte & 0x81 | kind << 1;
            }
        }
        at = at.saturating_add(4).saturating_add(size);
    }
    sample
}

/// What a picture says about others.
#[derive(Clone, Debug)]
struct Picture {
    index: usize,
    kind: u8,
    temporal_id: u8,
    poc: i32,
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
        self.raw.push(nal.to_vec());
        Some(())
    }
}

/// Reads the headers of pictures one after the other.
struct Headers {
    sets: Sets,
    /// Order count of the last picture that counts for the next one.
    before: i32,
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
            let mut reader = oc_hevc::bitreader::BitReader::new(&start[2..]);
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
                picture = Some(new);
            }
            let picture = picture.as_mut()?;
            if header.slice_type != SliceType::I && header.temporal_mvp {
                picture.motion.push(collocated(&header, picture)?);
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
    let mut headers = Headers { sets, before: 0 };
    let mut plan = Plan { first, remake: Vec::new(), renamed: Vec::new(), runs: Vec::new() };

    // From where the first picture can be decoded, to where pictures do not
    // depend any more on what comes before.
    let start = keyframe_before(&mut track, first)?;
    let next = plan.scan(&mut track, &mut headers, start, last)?;
    // And around the end, where pictures are gone that others could refer to.
    if let Some(gone) = (next..last).find(|&i| !track.keeps(i)) {
        let start = keyframe_before(&mut track, gone)?.max(next);
        plan.scan(&mut track, &mut headers, start, last)?;
    }

    let free = (0..64).rev().find(|id| !headers.sets.pps.contains_key(id))?;
    let sps = headers.sets.sps.values().next().filter(|_| headers.sets.sps.len() == 1)?;
    let mut encoder = SpliceEncoder::new(sps, free, None, 0).ok()?;
    let set = encoder.parameter_set();
    let mut made: BTreeMap<usize, Edit> = plan.renamed.iter().map(|&(i, kind)| (i, Edit::Kind(kind))).collect();
    let remade = plan.remake.len();
    plan.code(&mut track, &headers.sets.raw, &mut encoder, &mut made)?;

    let kept = (first..=last).filter(|&i| track.keeps(i));
    let samples: Vec<(Source, Option<Edit>)> = kept
        .map(|i| {
            let mut sample = track.samples[i].clone();
            let edit = made.remove(&i);
            sample.sample.sync = i == first || sample.sample.sync && !matches!(edit, Some(Edit::Made(_)));
            (sample, edit)
        })
        .collect();
    let mut config = config;
    match config.arrays.iter_mut().find(|(kind, _, _)| *kind == 34) {
        Some((_, _, units)) => units.push(set),
        None => config.arrays.push((34, true, vec![set])),
    }
    Some(Spliced { samples: in_order(samples), entry: entry_with(&track.entry.raw, &config.to_bytes())?, remade })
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

fn kind_of(sample: &[u8]) -> Option<u8> {
    split_length_prefixed(sample, 4).into_iter().map(|nal| nal[0] >> 1 & 63).find(|&kind| kind < 32)
}

fn keyframe_before(track: &mut Track, index: usize) -> Option<usize> {
    (0..=index).rev().find(|&i| {
        track.samples[i].sample.sync
            && track.read(i).and_then(|data| kind_of(&data)).is_some_and(|kind| (16..=23).contains(&kind))
    })
}

struct Plan {
    first: usize,
    /// Pictures to code once more.
    remake: Vec<Picture>,
    /// Copied pictures with another type.
    renamed: Vec<(usize, u8)>,
    /// Parts of the stream to decode, for the pictures in them.
    runs: Vec<Vec<Picture>>,
}

impl Plan {
    /// Looks at the pictures from the keyframe `start` on, up to one from which on
    /// all can stay. Returns the sample after that.
    fn scan(&mut self, track: &mut Track, headers: &mut Headers, start: usize, last: usize) -> Option<usize> {
        let mut there: HashSet<i32> = HashSet::new();
        let mut remade: HashSet<i32> = HashSet::new();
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
                    head = None;
                }
            }
            // After a keyframe and the pictures shown before it, all others only
            // use what comes after the keyframe.
            let settled = keyframe.is_some_and(|poc| picture.poc > poc);
            if settled && index > self.first {
                self.end_run(run);
                return Some(index);
            }
            let keep = track.keeps(index);
            run.push(picture.clone());
            index += 1;
            if !keep {
                there.remove(&picture.poc);
                continue;
            }
            if !picture.shown {
                return None;
            }
            let is_first = picture.index == self.first;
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
        self.end_run(run);
        Some(index)
    }

    fn end_run(&mut self, mut run: Vec<Picture>) {
        // What follows the last picture that is needed does not have to be decoded,
        // but for the decoder to give that one back.
        let needed = |picture: &Picture| self.remake.iter().any(|other| other.index == picture.index);
        match run.iter().rposition(needed) {
            Some(last) => run.truncate(last + 1),
            None => return,
        }
        self.runs.push(run);
    }

    /// Decodes and codes the pictures that need it.
    fn code(
        self,
        track: &mut Track,
        sets: &[Vec<u8>],
        encoder: &mut SpliceEncoder,
        made: &mut BTreeMap<usize, Edit>,
    ) -> Option<()> {
        let kept: HashSet<usize> = (0..track.samples.len()).filter(|&i| track.keeps(i)).collect();
        let renamed: BTreeMap<usize, u8> = self.renamed.iter().copied().collect();
        let mut bytes = 0;
        for run in &self.runs {
            let mut queue: VecDeque<&Picture> =
                self.remake.iter().filter(|p| run.iter().any(|other| other.index == p.index)).collect();
            // The order in which pictures come out: by order count, and in groups
            // that begin where counting does.
            let mut order: Vec<(usize, i32, usize)> = Vec::new();
            let mut group = 0;
            for (i, picture) in run.iter().enumerate() {
                if i > 0 && (16..=20).contains(&picture.kind) {
                    group += 1;
                }
                // The decoder leaves out those that depend on pictures before the
                // first one.
                let lost = matches!(picture.kind, 8 | 9) && run[0].poc > picture.poc && group == 0
                    && !run[1..i].iter().any(Picture::is_irap);
                if picture.shown && !lost {
                    order.push((group, picture.poc, picture.index));
                }
            }
            order.sort_unstable();
            let mut order = order.into_iter();
            let mut ready: BTreeMap<usize, DecodedFrame> = BTreeMap::new();
            let mut decoder = Decoder::with_threads(oc_media::default_threads().min(4));
            for set in sets {
                decoder.decode_frame(set).ok()?;
            }
            let mut take = |frame: DecodedFrame, queue: &mut VecDeque<&Picture>, made: &mut BTreeMap<usize, Edit>| {
                let (_, poc, index) = order.next()?;
                if frame.poc() != poc {
                    return None;
                }
                if queue.iter().any(|picture| picture.index == index) {
                    ready.insert(index, frame);
                }
                while let Some(frame) = queue.front().and_then(|picture| ready.remove(&picture.index)) {
                    let picture = queue.pop_front()?;
                    let leading = renamed.get(&picture.index);
                    let is_first = picture.index == self.first;
                    let head = run.iter().find(|other| other.index == self.first).map_or(i32::MIN, |other| other.poc);
                    let keep: Vec<i32> = match is_first {
                        true => Vec::new(),
                        false => run
                            .iter()
                            .filter(|other| picture.held.contains(&other.poc) && kept.contains(&other.index))
                            .map(|other| other.poc)
                            .filter(|&poc| poc >= head || picture.poc < head)
                            .collect(),
                    };
                    let place = Place {
                        nal_type: match leading {
                            _ if is_first => CRA,
                            Some(kind) => *kind,
                            None => picture.is_reference() as u8,
                        },
                        temporal_id: if is_first { 0 } else { picture.temporal_id },
                        poc: picture.poc,
                        keep: &keep,
                        predict: !is_first,
                    };
                    let nal = match [0, 1, 2].map(|c| frame.samples(c)) {
                        [Stored::Bytes(y), Stored::Bytes(u), Stored::Bytes(v)] => encoder.encode(Samples::Bytes([y, u, v]), place),
                        [Stored::Words(y), Stored::Words(u), Stored::Words(v)] => encoder.encode(Samples::Words([y, u, v]), place),
                        _ => return None,
                    };
                    let nal = nal.ok()?;
                    bytes += nal.len();
                    if bytes > track.budget {
                        return None;
                    }
                    let mut data = (nal.len() as u32).to_be_bytes().to_vec();
                    data.extend(nal);
                    made.insert(picture.index, Edit::Made(data));
                }
                Some(())
            };
            for picture in run {
                let sample = oc_mp4::read_at(
                    &mut track.file,
                    track.samples[picture.index].offset,
                    track.samples[picture.index].size as usize,
                )
                .ok()?;
                for nal in split_length_prefixed(&sample, 4) {
                    if let Some(frame) = decoder.decode_frame(nal).ok()? {
                        take(frame, &mut queue, made)?;
                    }
                }
            }
            let mut rest = decoder.flush();
            while let Some(frame) = rest.next_frame() {
                take(frame.ok()?, &mut queue, made)?;
            }
            if !queue.is_empty() {
                return None;
            }
        }
        Some(())
    }
}
