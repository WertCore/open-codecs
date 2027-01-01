//! The raw video file that the decoder tools write.

use std::io::Write;
use std::path::Path;

use oc_media::{Frame, FrameInfo};

use crate::new_file::NewFile;

/// Where frames go: to a file, if there is one, and into the count. Each is
/// written as it comes, so that only one is held, however long the video is.
/// If decoding fails, the ones before that remain, unless there was a file already:
/// then that remains.
pub struct Output {
    path: Option<String>,
    /// Open from the first frame on, so that a stream which cannot be decoded
    /// at all leaves no file.
    file: Option<NewFile>,
    /// The samples of one frame.
    samples: Vec<u8>,
    first: Option<FrameInfo>,
    frames: usize,
    bytes: u64,
    limit: usize,
}

impl Output {
    /// Takes at most `limit` frames. Without a path they are only counted.
    pub fn new(path: Option<String>, limit: usize) -> Output {
        Output {
            path,
            file: None,
            samples: Vec::new(),
            first: None,
            frames: 0,
            bytes: 0,
            limit,
        }
    }

    pub fn full(&self) -> bool {
        self.frames >= self.limit
    }

    /// Gives the file its name. An error if frames were wanted and there is none.
    pub fn finish(&mut self) -> Result<(), String> {
        if self.frames == 0 && self.limit > 0 {
            return Err("no picture could be decoded".into());
        }
        match (self.file.take(), &self.path) {
            (Some(file), Some(path)) => file.finish().map_err(|error| format!("{path}: {error}")),
            _ => Ok(()),
        }
    }

    fn open(&mut self) -> Result<(), String> {
        if let (Some(path), None) = (&self.path, &self.file) {
            let file = NewFile::create(Path::new(path));
            self.file = Some(file.map_err(|error| format!("{path}: {error}"))?.keep_part());
        }
        Ok(())
    }

    pub fn write(&mut self, frame: &Frame) -> Result<(), String> {
        if self.full() {
            return Ok(());
        }
        self.frames += 1;
        self.first.get_or_insert(frame.info);
        self.open()?;
        if let (Some(path), Some(file)) = (&self.path, &mut self.file) {
            self.samples.clear();
            frame.write_planar(&mut self.samples);
            self.bytes += self.samples.len() as u64;
            file.write_all(&self.samples)
                .map_err(|error| format!("{path}: {error}"))?;
        }
        Ok(())
    }

    pub fn path(&self) -> Option<&str> {
        self.path.as_deref()
    }

    pub fn frames(&self) -> usize {
        self.frames
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// What the first frame looks like.
    pub fn first(&self) -> Option<&FrameInfo> {
        self.first.as_ref()
    }
}
