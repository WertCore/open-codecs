//! A small, dependency-free reader of Core Audio Format files, after Apple's
//! "Core Audio Format Specification".
//!
//! It finds the audio description, the magic cookie, the channel layout and
//! the packets with the frames to drop around them. Whoever decodes the
//! packets gives the cookie a meaning. [`Index`] says where in a file they are
//! and keeps nothing of the audio in memory, [`File`] borrows them from a file
//! that is there.

mod layout;

use std::fmt;
use std::io::{self, Cursor, Read, Seek, SeekFrom};

pub use layout::{Label, Layout};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The data does not start with a CAF file header.
    NotCaf,
    /// A chunk ends after the file does.
    Truncated(&'static str),
    Malformed(&'static str),
    Unsupported(&'static str),
    Io(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotCaf => write!(f, "not a CAF file"),
            Error::Truncated(what) => write!(f, "truncated {what}"),
            Error::Malformed(what) => write!(f, "malformed CAF file: {what}"),
            Error::Unsupported(what) => write!(f, "unsupported: {what}"),
            Error::Io(error) => write!(f, "io error: {error}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Error {
        Error::Io(error.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// The most packets of a file. One takes a byte of the packet table and 24 in
/// [`Index::packets`].
pub const MAX_PACKETS: usize = 10_000_000;
/// The largest chunk other than the audio. A packet table of [`MAX_PACKETS`]
/// with the longest entries has this size.
const MAX_CHUNK: u64 = 100_000_024;

/// True when `data` starts like a CAF file.
pub fn is_caf(data: &[u8]) -> bool {
    data.starts_with(b"caff")
}

/// The audio description (`desc`) chunk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Description {
    pub sample_rate: f64,
    /// The codec, such as `alac` or `lpcm`.
    pub format: [u8; 4],
    pub flags: u32,
    /// 0 when every packet has its own size.
    pub bytes_per_packet: u32,
    /// 0 when every packet has its own length.
    pub frames_per_packet: u32,
    pub channels: u32,
    /// 0 for compressed formats.
    pub bits_per_channel: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Packet<'a> {
    pub data: &'a [u8],
    /// Samples per channel, as the file says.
    pub frames: u32,
}

/// How many of the frames in the packets are meant to be heard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frames {
    pub valid: u64,
    /// To drop at the start.
    pub priming: u32,
    /// To drop at the end.
    pub remainder: u32,
}

/// Where a packet is in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub offset: u64,
    pub size: u32,
    /// Samples per channel, as the file says.
    pub frames: u32,
}

/// What a file has, and where.
#[derive(Clone, Debug)]
pub struct Index {
    pub description: Description,
    /// The magic cookie (`kuki`), empty if there is none.
    pub cookie: Vec<u8>,
    /// From the `chan` chunk.
    pub layout: Option<Layout>,
    /// The offset and length of all packets back to back.
    pub data: (u64, u64),
    /// The packets of the packet table (`pakt`) that are whole. Files with
    /// packets of one size need no table: then this is empty, and `data` is to
    /// be cut into pieces of `bytes_per_packet`.
    pub packets: Vec<Place>,
    /// From the packet table.
    pub frames: Option<Frames>,
    /// The packets of the table that are not, or not all, in the file.
    pub missing: u64,
    /// The file ends before one of its chunks does.
    pub cut: bool,
}

#[derive(Clone, Debug)]
pub struct File<'a> {
    pub description: Description,
    /// The magic cookie (`kuki`), empty if there is none.
    pub cookie: Vec<u8>,
    /// From the `chan` chunk.
    pub layout: Option<Layout>,
    /// All packets back to back.
    pub data: &'a [u8],
    /// See [`Index::packets`].
    pub packets: Vec<Packet<'a>>,
    /// From the packet table.
    pub frames: Option<Frames>,
}

fn be32(data: &[u8], at: usize) -> Option<u32> {
    let bytes = data.get(at..at.checked_add(4)?)?;
    Some(u32::from_be_bytes(bytes.try_into().ok()?))
}

fn be64(data: &[u8], at: usize) -> Option<u64> {
    let bytes = data.get(at..at.checked_add(8)?)?;
    Some(u64::from_be_bytes(bytes.try_into().ok()?))
}

/// Reads up to `length` bytes, fewer only at the end of the file. Takes memory
/// only for what is there.
fn read(source: &mut (impl Read + Seek), offset: u64, length: u64) -> Result<Vec<u8>> {
    source.seek(SeekFrom::Start(offset))?;
    let mut bytes = Vec::new();
    source.take(length).read_to_end(&mut bytes)?;
    Ok(bytes)
}

impl Index {
    /// Reads all chunks but the audio. A file that ends early, as a recording
    /// that was interrupted or a part of a download, has the packets that are
    /// whole.
    pub fn open(source: &mut (impl Read + Seek)) -> Result<Index> {
        let length = source.seek(SeekFrom::End(0))?;
        let head = read(source, 0, 8)?;
        if !is_caf(&head) {
            return Err(Error::NotCaf);
        }
        if head.get(4..6) != Some(&[0, 1]) {
            return Err(Error::Unsupported("a CAF version other than 1"));
        }
        let mut description = None;
        let mut cookie = None;
        let mut layout = None;
        let mut table = None;
        let mut data = None;
        let mut cut = false;
        let mut pos = 8;
        while length.saturating_sub(pos) >= 12 {
            let head = read(source, pos, 12)?;
            let (Some(id), Some(size)) = (head.get(..4), be64(&head, 4)) else {
                break;
            };
            pos += 12;
            let left = length - pos;
            // A file that is still being written has an audio chunk of
            // unknown size, which is the last.
            let whole = size <= left || (size == u64::MAX && id == b"data");
            cut |= !whole;
            let size = size.min(left);
            match id {
                b"data" => {
                    // The edit count comes first.
                    data = data.or(Some((pos + 4.min(size), size.saturating_sub(4))));
                }
                b"desc" | b"kuki" | b"chan" | b"pakt" if size > MAX_CHUNK => {
                    return Err(Error::Unsupported("a chunk of over 100 MB"));
                }
                b"desc" => description = Some(parse_description(&read(source, pos, size)?)?),
                b"kuki" if whole => cookie = Some(read(source, pos, size)?),
                b"chan" => layout = Layout::parse(&read(source, pos, size)?),
                b"pakt" => table = Some(read(source, pos, size)?),
                _ => {}
            }
            pos += size;
        }
        let description = description.ok_or(Error::Malformed("no audio description"))?;
        let data = data.ok_or(Error::Malformed(if cut {
            "the file ends before the audio"
        } else {
            "no audio data"
        }))?;
        let mut index = Index {
            description,
            cookie: cookie.unwrap_or_default(),
            layout,
            data,
            packets: Vec::new(),
            frames: None,
            missing: 0,
            cut,
        };
        if let Some(table) = table {
            index.parse_table(&table)?;
        }
        Ok(index)
    }

    fn parse_table(&mut self, table: &[u8]) -> Result<()> {
        const SHORT: Error = Error::Truncated("packet table");
        let count = be64(table, 0).ok_or(SHORT)?;
        self.frames = Some(Frames {
            valid: be64(table, 8).ok_or(SHORT)?,
            priming: be32(table, 16).ok_or(SHORT)?,
            remainder: be32(table, 20).ok_or(SHORT)?,
        });
        let Description {
            bytes_per_packet,
            frames_per_packet,
            ..
        } = self.description;
        if bytes_per_packet != 0 && frames_per_packet != 0 {
            return Ok(());
        }
        let mut table = table.get(24..).unwrap_or_default();
        // Every packet takes at least a byte of the table.
        if count > table.len() as u64 && !self.cut {
            return Err(SHORT);
        }
        if count > MAX_PACKETS as u64 {
            return Err(Error::Unsupported("over 10000000 packets"));
        }
        self.packets.reserve_exact(table.len().min(count as usize));
        let (mut offset, length) = self.data;
        let end = offset + length;
        for left in (1..=count).rev() {
            let mut field = |fixed| match fixed {
                0 => variable(&mut table),
                fixed => Ok(fixed),
            };
            let entry = field(bytes_per_packet)
                .and_then(|size| field(frames_per_packet).map(|frames| (size, frames)));
            let (size, frames) = match entry {
                Ok((size, frames)) if u64::from(size) <= end - offset => (size, frames),
                Err(error) if !self.cut => return Err(error),
                _ => {
                    self.missing = left;
                    break;
                }
            };
            self.packets.push(Place {
                offset,
                size,
                frames,
            });
            offset += u64::from(size);
        }
        self.packets.shrink_to_fit();
        Ok(())
    }
}

impl<'a> File<'a> {
    /// Like [`Index::open`], but a file that is not whole is an error.
    pub fn parse(file: &'a [u8]) -> Result<File<'a>> {
        let index = Index::open(&mut Cursor::new(file))?;
        if index.cut || index.missing > 0 {
            return Err(Error::Truncated("file"));
        }
        if index.packets.is_empty() && index.description.bytes_per_packet == 0 && index.data.1 > 0 {
            return Err(Error::Malformed("no packet table"));
        }
        let part = |offset: u64, length: u64| &file[offset as usize..(offset + length) as usize];
        let packets = index.packets.iter().map(|place| Packet {
            data: part(place.offset, place.size.into()),
            frames: place.frames,
        });
        Ok(File {
            description: index.description,
            packets: packets.collect(),
            cookie: index.cookie,
            layout: index.layout,
            data: part(index.data.0, index.data.1),
            frames: index.frames,
        })
    }
}

fn parse_description(body: &[u8]) -> Result<Description> {
    let word = |at| be32(body, at).ok_or(Error::Truncated("audio description"));
    let rate = be64(body, 0).ok_or(Error::Truncated("audio description"))?;
    Ok(Description {
        sample_rate: f64::from_bits(rate),
        format: word(8)?.to_be_bytes(),
        flags: word(12)?,
        bytes_per_packet: word(16)?,
        frames_per_packet: word(20)?,
        channels: word(24)?,
        bits_per_channel: word(28)?,
    })
}

/// A number in groups of seven bits, all but the last with the top bit set.
fn variable(table: &mut &[u8]) -> Result<u32> {
    let mut value = 0u32;
    loop {
        let (&byte, rest) = table
            .split_first()
            .ok_or(Error::Truncated("packet table"))?;
        *table = rest;
        if value >> 25 != 0 {
            return Err(Error::Malformed("a packet table entry over 32 bits"));
        }
        value = value << 7 | (byte & 0x7f) as u32;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = id.to_vec();
        out.extend((body.len() as u64).to_be_bytes());
        out.extend(body);
        out
    }

    fn description(format: &[u8; 4], bytes: u32, frames: u32) -> Vec<u8> {
        let mut body = 96000f64.to_be_bytes().to_vec();
        body.extend(format);
        for value in [3, bytes, frames, 2, 0] {
            body.extend(u32::to_be_bytes(value));
        }
        chunk(b"desc", &body)
    }

    fn table(count: u64, entries: &[u8]) -> Vec<u8> {
        let mut body = count.to_be_bytes().to_vec();
        body.extend(5000u64.to_be_bytes());
        body.extend(100u32.to_be_bytes());
        body.extend(3092u32.to_be_bytes());
        body.extend(entries);
        chunk(b"pakt", &body)
    }

    fn file(chunks: &[Vec<u8>]) -> Vec<u8> {
        let mut out = b"caff\0\x01\0\0".to_vec();
        out.extend(chunks.concat());
        out
    }

    #[test]
    fn reads_all_chunks() {
        let mut audio = vec![0; 4];
        audio.extend((0..203u32).map(|i| i as u8));
        let mut layout = (101u32 << 16 | 2).to_be_bytes().to_vec();
        layout.extend([0; 8]);
        let file = file(&[
            description(b"alac", 0, 4096),
            chunk(b"chan", &layout),
            chunk(b"kuki", b"cookie"),
            chunk(b"free", &[0; 9]),
            chunk(b"data", &audio),
            table(2, &[0x81, 0x48, 3]),
        ]);
        let caf = File::parse(&file).unwrap();
        assert_eq!(caf.description.sample_rate, 96000.0);
        assert_eq!(&caf.description.format, b"alac");
        assert_eq!(caf.description.channels, 2);
        assert_eq!(caf.cookie, b"cookie");
        assert_eq!(caf.layout.unwrap().names(), "L R");
        let sizes: Vec<_> = caf
            .packets
            .iter()
            .map(|p| (p.data.len(), p.frames))
            .collect();
        assert_eq!(sizes, [(200, 4096), (3, 4096)]);
        assert_eq!(caf.packets[1].data, [200, 201, 202]);
        let frames = caf.frames.unwrap();
        assert_eq!(
            (frames.valid, frames.priming, frames.remainder),
            (5000, 100, 3092)
        );
    }

    #[test]
    fn packets_of_their_own_length_and_unknown_data_size() {
        let mut data = b"data".to_vec();
        data.extend(u64::MAX.to_be_bytes());
        data.extend([0, 0, 0, 0, 1, 2, 3]);
        let file = file(&[
            description(b"opus", 0, 0),
            table(2, &[1, 0x81, 0, 2, 7]),
            data,
        ]);
        let caf = File::parse(&file).unwrap();
        assert_eq!(
            caf.packets[0],
            Packet {
                data: &[1],
                frames: 128
            }
        );
        assert_eq!(
            caf.packets[1],
            Packet {
                data: &[2, 3],
                frames: 7
            }
        );
    }

    #[test]
    fn constant_packets_need_no_table() {
        let file = file(&[description(b"lpcm", 4, 1), chunk(b"data", &[0; 12])]);
        let caf = File::parse(&file).unwrap();
        assert!(caf.packets.is_empty() && caf.frames.is_none());
        assert_eq!(caf.data.len(), 8);
    }

    #[test]
    fn damage_is_an_error() {
        let desc = || description(b"alac", 0, 4096);
        let data = || chunk(b"data", &[0; 9]);
        let error = |chunks: &[Vec<u8>]| File::parse(&file(chunks)).unwrap_err();
        assert_eq!(File::parse(b"RIFF").unwrap_err(), Error::NotCaf);
        assert!(matches!(
            File::parse(b"caff\0\x02\0\0"),
            Err(Error::Unsupported(_))
        ));
        assert_eq!(error(&[desc()]), Error::Malformed("no audio data"));
        assert_eq!(
            error(&[desc(), data()]),
            Error::Malformed("no packet table")
        );
        // More packets than entries, more bytes than data, an endless number.
        let short = Error::Truncated("packet table");
        assert_eq!(error(&[desc(), table(u64::MAX, &[1]), data()]), short);
        let short = Error::Truncated("file");
        assert_eq!(error(&[desc(), table(1, &[6]), data()]), short);
        let long = Error::Malformed("a packet table entry over 32 bits");
        assert_eq!(error(&[desc(), table(1, &[0xff; 9]), data()]), long);
        let many = vec![0; MAX_PACKETS + 1];
        let table_of = |n: usize| [desc(), data(), table(n as u64, &many[..n])];
        assert_eq!(
            File::parse(&file(&table_of(1000))).unwrap().packets.len(),
            1000
        );
        let over = File::parse(&file(&table_of(MAX_PACKETS + 1))).unwrap_err();
        assert!(matches!(over, Error::Unsupported(_)));
        // A chunk that says it goes on after the file, also by more than 32 bits.
        for size in [1000u64, 1 << 32, u64::MAX - 1] {
            let mut free = chunk(b"free", &[]);
            free[4..].copy_from_slice(&size.to_be_bytes());
            let error = error(&[desc(), free, data()]);
            assert_eq!(error, Error::Malformed("the file ends before the audio"));
        }
        // The table comes last, so without its end there are no packets.
        let whole = file(&[desc(), data(), table(1, &[5])]);
        assert!(File::parse(&whole).is_ok());
        for cut in 0..whole.len() {
            assert!(File::parse(&whole[..cut]).is_err(), "cut at {cut}");
        }
    }

    #[test]
    fn what_is_there_of_a_file_that_ends_early() {
        let open = |file: &[u8]| Index::open(&mut Cursor::new(file));
        let audio: Vec<u8> = (0..34).collect();
        let table = table(3, &[10, 15, 5]);
        let first = file(&[
            description(b"alac", 0, 4096),
            table.clone(),
            chunk(b"data", &audio),
        ]);
        let start = first.len() - 30;
        let sizes = |index: &Index| index.packets.iter().map(|p| p.size).collect::<Vec<_>>();
        for (cut, want, missing) in [
            (0, &[10, 15, 5][..], 0),
            (1, &[10, 15], 1),
            (20, &[10], 2),
            (30, &[], 3),
        ] {
            let index = open(&first[..first.len() - cut]).unwrap();
            assert_eq!(
                (sizes(&index).as_slice(), index.missing, index.cut),
                (want, missing, cut > 0)
            );
            assert!(index.packets.iter().all(|p| p.offset >= start as u64));
        }
        // The table after the audio: without it, or with a part of it.
        let last = file(&[description(b"alac", 0, 4096), chunk(b"data", &audio), table]);
        let index = open(&last[..last.len() - 1]).unwrap();
        assert_eq!((sizes(&index), index.missing), (vec![10, 15], 1));
        let index = open(&last[..last.len() - 39]).unwrap();
        assert_eq!(
            (index.packets.len(), index.frames, index.data.1, index.cut),
            (0, None, 30, false)
        );
        for cut in 0..last.len() {
            let _ = open(&last[..cut]);
        }
        // Two packets that go on after the audio of a file that is whole.
        let long = file(&[
            description(b"alac", 0, 4096),
            chunk(b"data", &audio),
            self::table(3, &[10, 99, 5]),
        ]);
        let index = open(&long).unwrap();
        assert_eq!(
            (sizes(&index), index.missing, index.cut),
            (vec![10], 2, false)
        );
    }
}
