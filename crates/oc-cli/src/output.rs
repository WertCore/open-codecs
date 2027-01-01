//! The raw video file that the decoder tools write.

use std::fs::File;
use std::io::Write;

use oc_media::{Frame, FrameInfo};

/// Where frames go: to a file, if there is one, and into the count. Each is
/// written as it comes, so that only one is held, however long the video is.
/// If decoding fails, the ones before that remain.
pub struct Output {
    path: Option<String>,
    /// Open from the first frame on, so that a stream which cannot be decoded
    /// at all leaves no file.
    file: Option<File>,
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

    /// An error if frames were wanted and there is none.
    pub fn finish(&self) -> Result<(), String> {
        match self.frames {
            0 if self.limit > 0 => Err("no picture could be decoded".into()),
            _ => Ok(()),
        }
    }

    fn open(&mut self) -> Result<(), String> {
        if let (Some(path), None) = (&self.path, &self.file) {
            self.file = Some(File::create(path).map_err(|error| format!("{path}: {error}"))?);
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
