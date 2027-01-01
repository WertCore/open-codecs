use std::fmt;

use crate::crc;

/// A page, whose checksum is right.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Page<'a> {
    /// The first packet started on an earlier page.
    pub continued: bool,
    /// The first page of a logical stream.
    pub bos: bool,
    /// The last one.
    pub eos: bool,
    /// What the codec says about the position after the last packet that ends on
    /// this page; -1 if none does.
    pub granulepos: i64,
    pub serial: u32,
    pub sequence: u32,
    /// The lacing values: a packet goes on after one of 255 and ends with any other.
    pub segments: &'a [u8],
    pub data: &'a [u8],
}

/// Why there is no page at the start of some bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageError {
    /// They do not start with "OggS".
    NoCapturePattern,
    /// A version that is not 0.
    Version(u8),
    Checksum,
    /// The page has this many bytes, or more, and they are not all there.
    Needs(usize),
}

impl fmt::Display for PageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PageError::NoCapturePattern => write!(f, "Ogg capture pattern not found"),
            PageError::Version(version) => write!(f, "Ogg page version {version}"),
            PageError::Checksum => write!(f, "Ogg page CRC mismatch"),
            PageError::Needs(_) => write!(f, "truncated Ogg page"),
        }
    }
}

impl std::error::Error for PageError {}

const HEADER: usize = 27;

fn checksum(page: &[u8]) -> u32 {
    // The field itself counts as zeros.
    let crc = crc::update(crc::update(0, &page[..22]), &[0; 4]);
    crc::update(crc, &page[26..])
}

impl<'a> Page<'a> {
    /// The page at the start of `bytes`, and its size.
    pub fn parse(bytes: &'a [u8]) -> Result<(Page<'a>, usize), PageError> {
        let there = bytes.len().min(4);
        if bytes[..there] != b"OggS"[..there] {
            return Err(PageError::NoCapturePattern);
        }
        match bytes.get(4) {
            None | Some(0) => {}
            Some(&version) => return Err(PageError::Version(version)),
        }
        if bytes.len() < HEADER {
            return Err(PageError::Needs(HEADER));
        }
        let body = HEADER + bytes[26] as usize;
        let segments = bytes.get(HEADER..body).ok_or(PageError::Needs(body))?;
        let size = body + segments.iter().map(|&size| size as usize).sum::<usize>();
        let data = bytes.get(body..size).ok_or(PageError::Needs(size))?;
        let word = |at: usize| u32::from_le_bytes([0, 1, 2, 3].map(|i| bytes[at + i]));
        if checksum(&bytes[..size]) != word(22) {
            return Err(PageError::Checksum);
        }
        let page = Page {
            continued: bytes[5] & 1 != 0,
            bos: bytes[5] & 2 != 0,
            eos: bytes[5] & 4 != 0,
            granulepos: (u64::from(word(10)) << 32 | u64::from(word(6))) as i64,
            serial: word(14),
            sequence: word(18),
            segments,
            data,
        };
        Ok((page, size))
    }

    /// The bytes of this page in a file.
    ///
    /// # Panics
    ///
    /// If there are more than 255 segments, or `data` does not fill them exactly.
    pub fn to_bytes(&self) -> Vec<u8> {
        let sum: usize = self.segments.iter().map(|&size| size as usize).sum();
        assert!(self.segments.len() <= 255 && sum == self.data.len());
        let flags = self.continued as u8 | (self.bos as u8) << 1 | (self.eos as u8) << 2;
        let mut bytes = Vec::with_capacity(HEADER + self.segments.len() + sum);
        bytes.extend_from_slice(b"OggS");
        bytes.extend_from_slice(&[0, flags]);
        bytes.extend_from_slice(&self.granulepos.to_le_bytes());
        bytes.extend_from_slice(&self.serial.to_le_bytes());
        bytes.extend_from_slice(&self.sequence.to_le_bytes());
        bytes.extend_from_slice(&[0; 4]);
        bytes.push(self.segments.len() as u8);
        bytes.extend_from_slice(self.segments);
        bytes.extend_from_slice(self.data);
        let crc = checksum(&bytes);
        bytes[22..26].copy_from_slice(&crc.to_le_bytes());
        bytes
    }
}
