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
    /// HEVC slices of another type.
    Kind(u8),
    /// H.264 slices with other headers.
    Headers(Box<trim_avc::Headers>),
}

impl Edit {
    pub fn apply(&self, sample: Vec<u8>) -> Result<Vec<u8>, String> {
        match self {
            Edit::Made(data) => Ok(data.clone()),
            Edit::Kind(kind) => Ok(trim_hevc::with_kind(sample, *kind)),
            Edit::Headers(headers) => headers.apply(&sample),
        }
    }
}

/// A video that begins and ends somewhere.
pub struct Spliced {
    pub samples: Vec<Source>,
    /// The sample entry, with a parameter set more than before.
    pub entry: Vec<u8>,
    /// How many pictures were coded once more.
    pub remade: usize,
}

/// The samples of a track with the file they are in.
pub struct Track<'a> {
    pub file: File,
    pub samples: &'a [Source],
    pub entry: &'a SampleEntry,
    /// First and end of the times that are shown.
    pub from: i64,
    pub to: i64,
    /// The most that new pictures may take, in bytes.
    pub budget: usize,
}

impl Track<'_> {
    pub fn read(&mut self, index: usize) -> Option<Vec<u8>> {
        let sample = &self.samples[index];
        oc_mp4::read_at(&mut self.file, sample.offset, sample.size as usize).ok()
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

/// Puts samples that decode in a new order into the times that they had.
pub fn in_order(order: Vec<(Source, Option<Edit>)>) -> Vec<Source> {
    let mut slots: Vec<i64> = order.iter().map(|(sample, _)| sample.at).collect();
    slots.sort_unstable();
    let last = order.last().map_or(0, |(sample, _)| sample.sample.duration);
    let ends: Vec<i64> = slots.iter().skip(1).copied().chain(slots.last().map(|at| at + last as i64)).collect();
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
            sample.edit = edit;
            sample
        })
        .collect()
}
