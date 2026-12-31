//! A small, dependency-free reader of Core Audio Format files, after Apple's
//! "Core Audio Format Specification".
//!
//! It finds the audio description, the magic cookie, the channel layout and
//! the packets with the frames to drop around them. Whoever decodes the
//! packets gives the cookie a meaning. Everything borrows from the file.

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The data does not start with a CAF file header.
    NotCaf,
    /// A chunk ends after the file does.
    Truncated(&'static str),
    Malformed(&'static str),
    Unsupported(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotCaf => write!(f, "not a CAF file"),
            Error::Truncated(what) => write!(f, "truncated {what}"),
            Error::Malformed(what) => write!(f, "malformed CAF file: {what}"),
            Error::Unsupported(what) => write!(f, "unsupported: {what}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// The most packets of a file. One takes a byte of the packet table and 24 in
/// [`File::packets`].
pub const MAX_PACKETS: usize = 10_000_000;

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

#[derive(Clone, Debug)]
pub struct File<'a> {
    pub description: Description,
    /// The magic cookie (`kuki`), empty if there is none.
    pub cookie: &'a [u8],
    /// The layout tag of the `chan` chunk.
    pub channel_layout_tag: Option<u32>,
    /// All packets back to back.
    pub data: &'a [u8],
    /// The packets of the packet table (`pakt`). Files with packets of one
    /// size need no table: then this is empty, and `data` is to be cut into
    /// pieces of `bytes_per_packet`.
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

impl<'a> File<'a> {
    pub fn parse(file: &'a [u8]) -> Result<File<'a>> {
        if !is_caf(file) {
            return Err(Error::NotCaf);
        }
        if file.get(4..6) != Some(&[0, 1]) {
            return Err(Error::Unsupported("a CAF version other than 1"));
        }
        let mut description = None;
        let mut cookie: &[u8] = &[];
        let mut channel_layout_tag = None;
        let mut table = None;
        let mut data = None;

        let mut rest = file.get(8..).unwrap_or_default();
        while let (Some(id), Some(size)) = (rest.get(..4), be64(rest, 4)) {
            rest = &rest[12..];
            // A file that is still being written has an audio chunk of
            // unknown size, which is the last.
            let size = match size {
                u64::MAX if id == b"data" => rest.len(),
                size => usize::try_from(size).unwrap_or(usize::MAX),
            };
            let Some(body) = rest.get(..size) else {
                return Err(Error::Truncated(match id {
                    b"data" => "audio data",
                    _ => "chunk",
                }));
            };
            rest = &rest[size..];
            match id {
                b"desc" => description = Some(parse_description(body)?),
                b"kuki" => cookie = body,
                b"chan" => channel_layout_tag = be32(body, 0),
                b"pakt" => table = Some(body),
                // The edit count comes first.
                b"data" => data = Some(body.get(4..).ok_or(Error::Truncated("audio data"))?),
                _ => {}
            }
        }

        let description = description.ok_or(Error::Malformed("no audio description"))?;
        let data = data.ok_or(Error::Malformed("no audio data"))?;
        let mut packets = Vec::new();
        let mut frames = None;
        if let Some(table) = table {
            frames = Some(parse_table(table, &description, data, &mut packets)?);
        }
        if packets.is_empty() && description.bytes_per_packet == 0 && !data.is_empty() {
            return Err(Error::Malformed("no packet table"));
        }
        Ok(File {
            description,
            cookie,
            channel_layout_tag,
            data,
            packets,
            frames,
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

fn parse_table<'a>(
    table: &[u8],
    description: &Description,
    mut data: &'a [u8],
    packets: &mut Vec<Packet<'a>>,
) -> Result<Frames> {
    const SHORT: Error = Error::Truncated("packet table");
    let count = be64(table, 0).ok_or(SHORT)?;
    let frames = Frames {
        valid: be64(table, 8).ok_or(SHORT)?,
        priming: be32(table, 16).ok_or(SHORT)?,
        remainder: be32(table, 20).ok_or(SHORT)?,
    };
    if description.bytes_per_packet != 0 && description.frames_per_packet != 0 {
        return Ok(frames);
    }
    let mut table = table.get(24..).unwrap_or_default();
    // Every packet takes at least a byte of the table.
    if count > table.len() as u64 {
        return Err(SHORT);
    }
    if count > MAX_PACKETS as u64 {
        return Err(Error::Unsupported("over 10000000 packets"));
    }
    packets.reserve_exact(count as usize);
    for _ in 0..count {
        let size = match description.bytes_per_packet {
            0 => variable(&mut table)?,
            size => size,
        };
        let frames = match description.frames_per_packet {
            0 => variable(&mut table)?,
            frames => frames,
        };
        let packet = data
            .get(..size as usize)
            .ok_or(Error::Truncated("audio data"))?;
        data = &data[size as usize..];
        packets.push(Packet {
            data: packet,
            frames,
        });
    }
    Ok(frames)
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
        assert_eq!(caf.channel_layout_tag, Some(0x65_0002));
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
        let short = Error::Truncated("audio data");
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
            assert_eq!(error(&[desc(), free, data()]), Error::Truncated("chunk"));
        }
        // The table comes last, so without its end there are no packets.
        let whole = file(&[desc(), data(), table(1, &[5])]);
        assert!(File::parse(&whole).is_ok());
        for cut in 0..whole.len() {
            assert!(File::parse(&whole[..cut]).is_err(), "cut at {cut}");
        }
    }
}
