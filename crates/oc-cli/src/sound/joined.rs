use std::io::{self, Read, Seek, SeekFrom};

use super::packets::Source;

/// Parts of a file one after the other, as if they were all of it: AVI cuts a stream
/// wherever it likes.
pub struct Joined {
    source: Box<dyn Source>,
    /// Where each part is, and where it starts in the whole.
    parts: Vec<(u64, u64)>,
    length: u64,
    position: u64,
}

impl Joined {
    pub fn new(source: Box<dyn Source>, places: &[(u64, u32)]) -> Joined {
        let mut length = 0;
        let parts = places.iter().map(|&(offset, size)| {
            let part = (offset, length);
            length += u64::from(size);
            part
        });
        Joined {
            source,
            parts: parts.collect(),
            length,
            position: 0,
        }
    }

    pub fn len(&self) -> u64 {
        self.length
    }
}

impl Read for Joined {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let next = self.parts.partition_point(|part| part.1 <= self.position);
        let end = self.parts.get(next).map_or(self.length, |part| part.1);
        let left = end.saturating_sub(self.position);
        let size = left.min(out.len() as u64) as usize;
        if size == 0 {
            return Ok(0);
        }
        let (offset, start) = self.parts[next - 1];
        let at = offset + self.position - start;
        self.source.seek(SeekFrom::Start(at))?;
        let read = self.source.read(&mut out[..size])?;
        self.position += read as u64;
        Ok(read)
    }
}

impl Seek for Joined {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let target = match to {
            SeekFrom::Start(target) => Some(target),
            SeekFrom::Current(offset) => self.position.checked_add_signed(offset),
            SeekFrom::End(offset) => self.length.checked_add_signed(offset),
        };
        let before = || io::Error::new(io::ErrorKind::InvalidInput, "before the start");
        self.position = target.ok_or_else(before)?;
        Ok(self.position)
    }
}
