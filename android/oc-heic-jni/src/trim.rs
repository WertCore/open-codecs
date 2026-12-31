//! Cuts a video between keyframes without changing the pictures that stay.
//!
//! Pictures depend on others that come before them in the file. After a cut, the
//! few that depend on removed ones are coded once more, without any loss and for
//! their place in the stream that is there. All others keep their coded data and
//! find what they refer to, so every picture has the samples that it had before.
//!
//! Nothing of the removed pictures is in the new stream, also not as pictures
//! that are not shown.

use std::fs::File;

use oc_mp4::hvcc::SampleEntry;

use crate::export::Source;
use crate::{trim_avc, trim_hevc};

/// What is different from the bytes of a sample in the file.
#[derive(Clone, Debug)]
pub enum Edit {
    /// Other data altogether.
    Made(Vec<u8>),
    /// These bytes are zero.
    Blank(std::ops::Range<usize>),
    /// HEVC slices of another type, or with fewer reference pictures.
    Slices(Box<trim_hevc::Slices>),
    /// H.264 slices with other headers.
    Headers(Box<trim_avc::Headers>),
}

impl Edit {
    pub fn apply(&self, sample: Vec<u8>) -> Result<Vec<u8>, String> {
        match self {
            Edit::Made(data) => Ok(data.clone()),
            Edit::Blank(range) => {
                let mut sample = sample;
                sample.get_mut(range.clone()).ok_or("a packet is shorter than it was")?.fill(0);
                Ok(sample)
            }
            Edit::Slices(slices) => slices.apply(&sample).ok_or_else(|| "cannot write a slice header".to_string()),
            Edit::Headers(headers) => headers.apply(&sample),
        }
    }
}

/// A video that begins and ends somewhere.
pub struct Spliced {
    pub samples: Vec<Source>,
    /// The sample entry, with a parameter set more than before.
    pub entry: Vec<u8>,
    /// Times of pictures to look at afterwards, whether they are as before.
    pub exact: Vec<i64>,
}

/// The samples of a track with the file they are in. All of them are inside of it
/// and together no larger.
pub struct Track<'a> {
    pub file: File,
    pub samples: &'a [Source],
    pub entry: &'a SampleEntry,
    /// First and end of the times that are shown.
    pub from: i64,
    pub to: i64,
    /// The most that new pictures may take, in bytes.
    pub budget: usize,
    /// Ends everything as soon as possible.
    pub cancelled: &'a dyn Fn() -> bool,
    /// Receives how many samples were read. Each is read a few times at most.
    pub worked: &'a dyn Fn(usize),
    pub reads: usize,
}

/// Pictures with more pixels are not coded once more: those of the largest level
/// of HEVC have 35.7 million.
pub const MAX_PIXELS: usize = 36 << 20;

/// Beginning of a sample, for what kind of picture it is.
const HEAD: u32 = 4096;

impl Track<'_> {
    /// `None` after a cancellation, too.
    pub fn read(&mut self, index: usize) -> Option<Vec<u8>> {
        self.read_up_to(index, u32::MAX)
    }

    fn read_up_to(&mut self, index: usize, most: u32) -> Option<Vec<u8>> {
        if (self.cancelled)() {
            return None;
        }
        self.reads += 1;
        (self.worked)(self.reads);
        let sample = &self.samples[index];
        oc_mp4::read_at(&mut self.file, sample.offset, sample.size.min(most) as usize).ok()
    }

    /// Whether a sample has a unit whose first byte is like this. Units have
    /// lengths of four bytes.
    pub fn has_unit(&mut self, index: usize, like: impl Fn(u8) -> bool) -> Option<bool> {
        for most in [HEAD, u32::MAX] {
            let data = self.read_up_to(index, most)?;
            let mut at = 0usize;
            while let Some(&[a, b, c, d, first]) = data.get(at..at + 5).and_then(|v| <&[u8; 5]>::try_from(v).ok()) {
                if like(first) {
                    return Some(true);
                }
                at = at.saturating_add(4).saturating_add(u32::from_be_bytes([a, b, c, d]) as usize);
            }
            if self.samples[index].size <= most {
                break;
            }
        }
        Some(false)
    }

    pub fn keeps(&self, index: usize) -> bool {
        (self.from..self.to).contains(&self.samples[index].shown())
    }
}

/// `None` when the video is of a kind for which this is not possible, or it would
/// take too much space.
pub fn splice(track: Track) -> Option<Spliced> {
    match &track.entry.fourcc {
        b"hvc1" | b"hev1" => trim_hevc::splice(track),
        b"avc1" | b"avc3" => trim_avc::splice(track),
        _ => None,
    }
}

/// Puts samples that decode in a new order into the times that they had, without the
/// gaps of those between them that are gone. FFmpeg ends a video at a keyframe that
/// lasts to the end, also when a picture before it follows in the file.
pub fn in_order(order: Vec<(Source, Option<Edit>)>) -> Vec<Source> {
    let mut slots: Vec<i64> = order.iter().map(|(sample, _)| sample.at).collect();
    slots.sort_unstable();
    let longest = order.iter().map(|(sample, _)| sample.sample.duration as i64).max().unwrap_or(0);
    for i in 1..slots.len() {
        slots[i] = slots[i].min(slots[i - 1] + longest);
    }
    // The track is as long as its pictures.
    let end = order.iter().map(|(sample, _)| sample.shown() + sample.sample.duration as i64).max();
    let end = end.max(slots.last().map(|at| at + 1));
    let ends: Vec<i64> = slots.iter().skip(1).copied().chain(end).collect();
    order
        .into_iter()
        .zip(slots.into_iter().zip(ends))
        .map(|((mut sample, edit), (at, end))| {
            sample.sample.offset = (sample.shown() - at) as i32;
            sample.sample.duration = (end - at) as u32;
            sample.at = at;
            if let Some(Edit::Made(data)) = &edit {
                sample.size = data.len() as u32;
            }
            sample.edit = edit.map(Box::new);
            sample
        })
        .collect()
}
