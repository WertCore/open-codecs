use std::fs::File;
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// What a WAVE file says of its samples.
#[derive(Clone, Copy, Debug)]
pub struct Format {
    pub channels: u16,
    pub sample_rate: u32,
    /// Bits of integers that are written as they are, or nothing for floats,
    /// which are written with 16.
    pub bits: Option<u32>,
    /// The speakers of the channels, for integers.
    pub mask: u32,
}

impl Format {
    /// Whether the samples can be in the same file. Other speakers are no reason for
    /// another.
    pub fn is_same(&self, other: &Format) -> bool {
        let of = |f: &Format| (f.channels, f.sample_rate, f.bits);
        of(self) == of(other)
    }
}

/// What the header says of the length where it cannot be corrected at the end.
const ENDLESS: u64 = 0xFFFF_0000;

/// The name of the `number`th file of what does not fit into one: `a.part2.wav`.
pub fn part_path(path: &Path, number: u32) -> PathBuf {
    let mut name = path.file_stem().unwrap_or_default().to_os_string();
    name.push(format!(".part{number}"));
    if let Some(extension) = path.extension() {
        name.push(".");
        name.push(extension);
    }
    path.with_file_name(name)
}

/// Writes a file that is opened for the first samples, so that one which was there
/// stays if there are none.
pub struct Writer {
    path: PathBuf,
    /// The file that is written now, from 1 on, and the path of the first.
    part: u32,
    first: PathBuf,
    format: Format,
    raw: bool,
    /// Bytes of samples so far.
    pub(super) written: u64,
    bytes: Vec<u8>,
    /// Not before the first samples.
    file: Option<BufWriter<File>>,
    /// Not a pipe.
    can_seek: bool,
}

impl Writer {
    pub fn new(path: &Path, format: Format, raw: bool) -> Writer {
        Writer {
            path: path.to_path_buf(),
            part: 1,
            first: path.to_path_buf(),
            format,
            raw,
            written: 0,
            bytes: Vec::new(),
            file: None,
            can_seek: true,
        }
    }

    fn failed(&self, error: io::Error) -> String {
        format!("{}: {error}", self.path.display())
    }

    /// The header of a WAVE file with `length` bytes of samples, or nothing.
    fn header(&self, length: u64) -> Result<Vec<u8>, String> {
        if self.raw {
            return Ok(Vec::new());
        }
        let Format {
            channels,
            sample_rate,
            bits,
            mask,
        } = self.format;
        let header = match bits {
            Some(bits) => oc_wav::pcm_header(channels, sample_rate, bits, mask, length),
            None => oc_wav::canonical_header(channels, sample_rate, length),
        };
        header.map_err(|error| error.to_string())
    }

    /// How many bytes there are with `samples` more, or an error if the file
    /// cannot have that many.
    pub fn has_room_for(&self, samples: u64) -> Result<u64, String> {
        let size = match (self.raw, self.format.bits) {
            (true, _) => 4,
            (false, Some(bits)) => u64::from(bits.div_ceil(8)),
            (false, None) => 2,
        };
        let bytes = samples
            .checked_mul(size)
            .and_then(|bytes| self.written.checked_add(bytes))
            .ok_or("the audio is too long")?;
        self.header(bytes).map(|_| bytes)
    }

    pub fn integers(&mut self, samples: &[i32]) -> Result<(), String> {
        let written = self.has_room_for(samples.len() as u64)?;
        let bits = self.format.bits.unwrap_or(16);
        self.bytes.clear();
        if self.raw {
            let scale = 1.0 / (1u64 << (bits - 1)) as f32;
            let floats = samples.iter().map(|&s| s as f32 * scale);
            self.bytes.extend(floats.flat_map(f32::to_le_bytes));
        } else {
            oc_wav::pack_pcm(samples, bits, &mut self.bytes);
        }
        self.append(written)
    }

    pub fn floats(&mut self, samples: &[f32]) -> Result<(), String> {
        let written = self.has_room_for(samples.len() as u64)?;
        self.bytes.clear();
        if self.raw {
            self.bytes
                .extend(samples.iter().flat_map(|s| s.to_le_bytes()));
        } else {
            let samples = samples.iter().map(|&s| oc_wav::to_pcm16(s));
            self.bytes.extend(samples.flat_map(i16::to_le_bytes));
        }
        self.append(written)
    }

    /// Silence of so many samples per channel, if that and `next` samples after it
    /// have room.
    pub fn silence(&mut self, frames: u64, next: usize) -> Result<(), String> {
        const ZEROS: usize = 16 << 10;
        let mut left = frames.saturating_mul(self.format.channels.into());
        self.has_room_for(left.saturating_add(next as u64))?;
        while left > 0 {
            let count = left.min(ZEROS as u64) as usize;
            match self.format.bits {
                Some(_) => self.integers(&[0; ZEROS][..count])?,
                None => self.floats(&[0.0; ZEROS][..count])?,
            }
            left -= count as u64;
        }
        Ok(())
    }

    fn append(&mut self, written: u64) -> Result<(), String> {
        if self.bytes.is_empty() {
            return Ok(());
        }
        let bytes = std::mem::take(&mut self.bytes);
        let result = self.file().and_then(|file| file.write_all(&bytes));
        self.bytes = bytes;
        self.written = written;
        result.map_err(|error| self.failed(error))
    }

    fn file(&mut self) -> io::Result<&mut BufWriter<File>> {
        if self.file.is_none() {
            let mut file = File::create(&self.path)?;
            self.can_seek = file.stream_position().is_ok();
            let length = if self.can_seek { 0 } else { ENDLESS };
            let mut file = BufWriter::new(file);
            file.write_all(&self.header(length).unwrap_or_default())?;
            self.file = Some(file);
        }
        self.file
            .as_mut()
            .ok_or_else(|| io::ErrorKind::NotFound.into())
    }

    /// Whether there is a file, or a part of one.
    pub fn has_begun(&self) -> bool {
        self.part > 1 || self.file.is_some()
    }

    /// Goes on with samples of another format, which a WAVE file cannot have: in a
    /// file of their own, if there were any before.
    pub fn next_part(&mut self, format: Format) -> Result<(), String> {
        if self.file.is_some() {
            self.finish()?;
            self.file = None;
            self.written = 0;
            self.part += 1;
            self.path = part_path(&self.first, self.part);
        }
        self.format = format;
        Ok(())
    }

    /// How many files there are.
    pub fn parts(&self) -> u32 {
        self.part
    }

    /// Corrects the header, and makes a file if there were no samples.
    pub fn finish(&mut self) -> Result<(), String> {
        let header = self.header(self.written)?;
        let odd = !self.raw && self.written % 2 != 0;
        let result = self.file().and_then(|file| {
            file.write_all(&[0][..odd as usize])?;
            file.flush()
        });
        let result = result.and_then(|()| match &mut self.file {
            Some(file) if self.can_seek && !header.is_empty() => {
                file.seek(SeekFrom::Start(0))?;
                file.write_all(&header)?;
                file.flush()
            }
            _ => Ok(()),
        });
        result.map_err(|error| self.failed(error))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn another_format_is_another_file() {
        let name = format!("oc_parts_{}.a.wav", std::process::id());
        let path = std::env::temp_dir().join(name);
        let format = |channels, bits| Format {
            channels,
            sample_rate: 8000,
            bits: Some(bits),
            mask: 0,
        };
        let mut writer = Writer::new(&path, format(1, 16), false);
        // Nothing was written yet.
        writer.next_part(format(2, 16)).unwrap();
        writer.integers(&[1, 2, 3, 4]).unwrap();
        writer.next_part(format(1, 24)).unwrap();
        writer.integers(&[5]).unwrap();
        writer.finish().unwrap();
        assert_eq!(writer.parts(), 2);
        let second = part_path(&path, 2);
        assert!(second.to_string_lossy().ends_with(".a.part2.wav"));
        for (path, channels, length) in [(path, 2, 8), (second, 1, 3)] {
            let index = oc_wav::Index::open(&mut File::open(&path).unwrap()).unwrap();
            assert_eq!((index.channels, index.data.1), (channels, length));
            std::fs::remove_file(path).unwrap();
        }
    }
}
