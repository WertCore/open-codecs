//! Movie fragments (ISO/IEC 14496-12, 8.8): the samples of a file that was
//! written piece by piece, each piece with a small header of its own.
//!
//! They are appended to the tables of the track, as if the file had been
//! written at once, so nobody else has to know about them.

use std::collections::HashMap;

use crate::bytes::{find_child, find_children, Buf};
use crate::{ConstantSizes, Movie, Track};

/// What a fragment does not say of its samples, from `trex` or `tfhd`.
#[derive(Clone, Copy, Default)]
struct Defaults {
    /// The number of the sample entry, from 1 on.
    entry: u32,
    duration: u32,
    size: u32,
    flags: u32,
}

/// In `sample_flags`: another sample is needed to decode this one.
const NOT_SYNC: u32 = 0x1_0000;

#[derive(Default)]
struct State {
    defaults: Defaults,
    /// The decode time after the last sample, in the timescale of the track.
    time: u64,
    /// Whether all samples so far are sync samples, which an empty `stss` says.
    all_sync: bool,
    /// Samples that `ctts` has an offset for. Without any, all are 0.
    offsets: u32,
    used: bool,
}

/// What is known of the tracks from one fragment to the next.
pub(crate) struct Fragments {
    /// From the track id to its place in the movie and here.
    tracks: HashMap<u32, usize>,
    states: Vec<State>,
}

impl Fragments {
    /// Starts after the samples that the movie box has itself.
    pub(crate) fn new(moov: &[u8], movie: &Movie) -> Fragments {
        let mut tracks = HashMap::new();
        let mut states = Vec::new();
        for (index, track) in movie.tracks.iter().enumerate() {
            tracks.entry(track.id).or_insert(index);
            states.push(State {
                time: track.sum_stts(),
                all_sync: track.stss.is_empty(),
                offsets: track.ctts.iter().fold(0, |n, run| run.0.saturating_add(n)),
                ..State::default()
            });
        }
        let mut fragments = Fragments { tracks, states };
        let mvex = find_child(moov, "mvex").unwrap_or_default();
        for trex in find_children(mvex, "trex") {
            let _ = fragments.parse_trex(trex);
        }
        fragments
    }

    fn parse_trex(&mut self, body: &[u8]) -> crate::Result<()> {
        let mut b = Buf::new(body);
        b.full_box()?;
        let id = b.u32()?;
        let defaults = Defaults {
            entry: b.u32()?,
            duration: b.u32()?,
            size: b.u32()?,
            flags: b.u32()?,
        };
        if let Some(&index) = self.tracks.get(&id) {
            self.states[index].defaults = defaults;
        }
        Ok(())
    }

    /// Appends the samples of the `moof` at `pos` with this content.
    pub(crate) fn add(
        &mut self,
        moof: &[u8],
        pos: u64,
        movie: &mut Movie,
        room: &mut ConstantSizes,
    ) {
        let mut end = pos;
        for traf in find_children(moof, "traf") {
            // What can be read of a damaged one is there already.
            let _ = self.add_track(traf, pos, &mut end, movie, room);
        }
    }

    /// `end` is where the data of the track fragment before this one ends.
    fn add_track(
        &mut self,
        traf: &[u8],
        moof: u64,
        end: &mut u64,
        movie: &mut Movie,
        room: &mut ConstantSizes,
    ) -> crate::Result<()> {
        let mut b = Buf::new(find_child(traf, "tfhd").unwrap_or_default());
        let (_, flags) = b.full_box()?;
        let Some(&index) = self.tracks.get(&b.u32()?) else {
            return Ok(());
        };
        let (state, track) = (&mut self.states[index], &mut movie.tracks[index]);
        // 8.8.7.1: an offset of its own, or the place of the `moof` if that is
        // said or this is the first one, or else the end of the data before.
        let base = match flags {
            f if f & 1 != 0 => b.u64()?,
            f if f & 0x2_0000 != 0 => moof,
            _ => *end,
        };
        let mut defaults = state.defaults;
        if flags & 2 != 0 {
            defaults.entry = b.u32()?;
        }
        for (flag, value) in [
            (8, &mut defaults.duration),
            (0x10, &mut defaults.size),
            (0x20, &mut defaults.flags),
        ] {
            if flags & flag != 0 {
                *value = b.u32()?;
            }
        }
        if let Some(tfdt) = find_child(traf, "tfdt") {
            let mut b = Buf::new(tfdt);
            let (version, _) = b.full_box()?;
            let time = if version == 1 {
                b.u64()?
            } else {
                u64::from(b.u32()?)
            };
            state.start_at(time, track);
        }
        state.used = true;
        let mut next = base;
        for trun in find_children(traf, "trun") {
            next = state.add_run(trun, base, next, defaults, track, room)?;
            *end = next;
        }
        Ok(())
    }

    /// Gives the tracks and the movie the durations that only the fragments
    /// have.
    pub(crate) fn finish(&self, movie: &mut Movie) {
        let mut seconds = 0f64;
        for (track, state) in movie.tracks.iter_mut().zip(&self.states) {
            if state.used {
                track.duration = state.time - track.start;
            }
            seconds = seconds.max(track.duration_seconds());
        }
        if movie.duration == 0 {
            movie.duration = (seconds * f64::from(movie.timescale)).round() as u64;
        }
    }
}

impl State {
    /// A fragment starts at `time`. What is missing before it makes the last
    /// sample longer, so that all later ones are at their time.
    fn start_at(&mut self, time: u64, track: &mut Track) {
        let Some(gap) = time.checked_sub(self.time).filter(|&gap| gap > 0) else {
            return;
        };
        self.time = time;
        while track.stts.last().is_some_and(|run| run.0 == 0) {
            track.stts.pop();
        }
        let Some(last) = track.stts.last_mut() else {
            track.start = time;
            return;
        };
        let longer = u64::from(last.1).saturating_add(gap);
        last.0 -= 1;
        if last.0 == 0 {
            track.stts.pop();
        }
        // `stts` has 32 bits for it, which is a day at any timescale in use.
        track
            .stts
            .push((1, u32::try_from(longer).unwrap_or(u32::MAX)));
    }

    /// Appends a `trun`. Returns where its data ends.
    fn add_run(
        &mut self,
        trun: &[u8],
        base: u64,
        next: u64,
        defaults: Defaults,
        track: &mut Track,
        room: &mut ConstantSizes,
    ) -> crate::Result<u64> {
        let mut b = Buf::new(trun);
        let (_, flags) = b.full_box()?;
        let count = b.u32()?;
        let offset = if flags & 1 != 0 {
            let offset = i64::from(b.u32()? as i32);
            base.checked_add_signed(offset)
                .ok_or_else(|| crate::bytes::err("a run before the start of the file"))?
        } else {
            next
        };
        let first_flags = if flags & 4 != 0 { Some(b.u32()?) } else { None };
        let fields = (flags >> 8 & 15).count_ones() as usize;
        // Without fields a run is only a number of samples, which has to come out
        // of what such tables may take.
        let count = if fields == 0 {
            room.take(count, defaults.size)
        } else {
            (b.remaining() / (4 * fields)).min(count as usize)
        };
        if count == 0 {
            return Ok(offset);
        }
        track.stco.push(offset);
        let run = (count as u32, defaults.entry.max(1));
        if track.stsc.last().map_or(true, |last| (last.1, last.2) != run) {
            track.stsc.push((track.stco.len() as u32, run.0, run.1));
        }
        let mut end = offset;
        for i in 0..count {
            let mut field = |flag: u32, default| match flags & flag {
                0 => Ok(default),
                _ => b.u32(),
            };
            let duration = field(0x100, defaults.duration)?;
            let size = field(0x200, defaults.size)?;
            let own = field(0x400, defaults.flags)?;
            let shift = field(0x800, 0)? as i32;
            let own = first_flags.filter(|_| i == 0).unwrap_or(own);
            self.mark(own & NOT_SYNC == 0, track);
            self.shift(shift, track);
            track.stsz.push(size);
            push_run(&mut track.stts, duration);
            self.time = self.time.saturating_add(duration.into());
            end = end.saturating_add(size.into());
        }
        Ok(end)
    }

    /// Notes whether the next sample is a sync sample.
    fn mark(&mut self, sync: bool, track: &mut Track) {
        let number = track.stsz.len() as u32 + 1;
        if self.all_sync && !sync {
            self.all_sync = false;
            track.stss.extend(1..number);
            if track.stss.is_empty() {
                // Nothing would say that all are. There is no sample 0.
                track.stss.push(0);
            }
        } else if !self.all_sync && sync {
            track.stss.push(number);
        }
    }

    /// Notes the composition offset of the next sample.
    fn shift(&mut self, offset: i32, track: &mut Track) {
        let before = track.stsz.len() as u32;
        if offset == 0 && self.offsets == 0 {
            return;
        }
        if self.offsets < before {
            track.ctts.push((before - self.offsets, 0));
        }
        push_run(&mut track.ctts, offset);
        self.offsets = before + 1;
    }
}

fn push_run<T: PartialEq>(runs: &mut Vec<(u32, T)>, value: T) {
    match runs.last_mut() {
        Some((count, last)) if *last == value => *count += 1,
        _ => runs.push((1, value)),
    }
}
