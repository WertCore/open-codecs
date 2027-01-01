//! The files that the tools write: each is opened for the first thing that was
//! decoded, so that a run which decodes nothing leaves an older one as it is.

use std::fs::File;
use std::io::Write;
use std::path::Path;

use oc_media::{Frame, FrameInfo};

/// An error if both are the same file, whatever they are called.
pub fn check_paths(input: impl AsRef<Path>, output: impl AsRef<Path>) -> Result<(), String> {
    if is_same(input.as_ref(), output.as_ref()) {
        return Err("the output would overwrite the input".into());
    }
    Ok(())
}

#[cfg(unix)]
fn is_same(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    let file = |path| std::fs::metadata(path).ok().filter(|file| file.is_file());
    match (file(a), file(b)) {
        (Some(a), Some(b)) => (a.dev(), a.ino()) == (b.dev(), b.ino()),
        _ => false,
    }
}

#[cfg(not(unix))]
fn is_same(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

/// Where frames go: to a file, if there is one, and into the count. Each is
/// written as it comes, so that only one is held, however long the video is.
/// If decoding fails, the ones before that remain, and dropping this says so.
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
    pub fn finish(&mut self) -> Result<(), String> {
        self.file = None;
        if self.frames == 0 && self.limit > 0 {
            return Err("no picture could be decoded".into());
        }
        Ok(())
    }

    fn open(&mut self) -> Result<(), String> {
        if let (Some(path), None) = (&self.path, &self.file) {
            self.file = Some(File::create(path).map_err(|error| format!("{path}: {error}"))?);
        }
        Ok(())
    }

    pub fn write(&mut self, frame: &Frame) -> Result<(), String> {
        if !self.full() {
            self.first.get_or_insert(frame.info);
        }
        self.write_with(|samples| {
            frame.write_planar(samples);
            Ok(())
        })
    }

    /// Writes what `fill` puts into the buffer as one frame. If it fails, the
    /// file stays as it is.
    pub fn write_with(&mut self, fill: impl FnOnce(&mut Vec<u8>) -> Result<(), String>) -> Result<(), String> {
        if self.full() {
            return Ok(());
        }
        if self.path.is_some() {
            self.samples.clear();
            fill(&mut self.samples)?;
        }
        self.frames += 1;
        self.open()?;
        if let (Some(path), Some(file)) = (&self.path, &mut self.file) {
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

impl Drop for Output {
    fn drop(&mut self) {
        if let (Some(path), Some(_)) = (&self.path, &self.file) {
            let frames = self.frames;
            eprintln!("{path}: has the {frames} picture(s) before the error");
        }
    }
}
