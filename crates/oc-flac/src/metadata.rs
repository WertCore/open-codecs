//! The blocks before the sound (RFC 9639, 8).
//!
//! They are parsed where they lie. Nothing is allocated by a number that a block
//! has in it without the bytes to go with it.

use crate::{Error, Result, MAX_CHANNELS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockKind {
    StreamInfo,
    Padding,
    Application,
    SeekTable,
    VorbisComment,
    CueSheet,
    Picture,
    /// Reserved.
    Other(u8),
}

impl BlockKind {
    pub fn name(self) -> &'static str {
        match self {
            BlockKind::StreamInfo => "STREAMINFO",
            BlockKind::Padding => "PADDING",
            BlockKind::Application => "APPLICATION",
            BlockKind::SeekTable => "SEEKTABLE",
            BlockKind::VorbisComment => "VORBIS_COMMENT",
            BlockKind::CueSheet => "CUESHEET",
            BlockKind::Picture => "PICTURE",
            BlockKind::Other(_) => "a reserved block",
        }
    }
}

/// The header before each block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockHeader {
    pub last: bool,
    pub kind: BlockKind,
    pub length: u32,
}

impl BlockHeader {
    pub const LENGTH: usize = 4;

    pub fn parse(bytes: [u8; 4]) -> Result<BlockHeader> {
        let [first, a, b, c] = bytes;
        Ok(BlockHeader {
            last: first & 0x80 != 0,
            kind: match first & 0x7f {
                0 => BlockKind::StreamInfo,
                1 => BlockKind::Padding,
                2 => BlockKind::Application,
                3 => BlockKind::SeekTable,
                4 => BlockKind::VorbisComment,
                5 => BlockKind::CueSheet,
                6 => BlockKind::Picture,
                127 => return Err(Error::Malformed("a forbidden metadata block type")),
                other => BlockKind::Other(other),
            },
            length: u32::from_be_bytes([0, a, b, c]),
        })
    }
}

/// Takes numbers and strings off the front of a block.
struct Fields<'a>(&'a [u8]);

impl<'a> Fields<'a> {
    fn bytes(&mut self, count: usize) -> Result<&'a [u8]> {
        if count > self.0.len() {
            return Err(Error::Malformed("a metadata block is too short"));
        }
        let (bytes, rest) = self.0.split_at(count);
        self.0 = rest;
        Ok(bytes)
    }

    fn number(&mut self, bytes: usize) -> Result<u64> {
        let bytes = self.bytes(bytes)?;
        Ok(bytes.iter().fold(0, |n, &byte| n << 8 | u64::from(byte)))
    }

    fn string(&mut self) -> Result<&'a [u8]> {
        let length = self.number(4)?;
        self.bytes(length as usize)
    }

    /// Lengths in comments are little endian, alone in the format.
    fn little(&mut self) -> Result<u32> {
        let bytes = self.bytes(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamInfo {
    pub min_block: u32,
    pub max_block: u32,
    /// Bytes, or 0 if unknown.
    pub min_frame: u32,
    pub max_frame: u32,
    pub sample_rate: u32,
    pub channels: usize,
    pub bit_depth: u32,
    /// Samples per channel, if known.
    pub total: Option<u64>,
    /// Of all samples, if known; see [`crate::Md5`].
    pub md5: Option<[u8; 16]>,
}

impl StreamInfo {
    pub const LENGTH: usize = 34;

    pub fn parse(block: &[u8]) -> Result<StreamInfo> {
        let mut fields = Fields(block);
        let mut number = |bytes| fields.number(bytes);
        let (min_block, max_block) = (number(2)? as u32, number(2)? as u32);
        let (min_frame, max_frame) = (number(3)? as u32, number(3)? as u32);
        let packed = number(8)?;
        let md5 = fields.bytes(16)?;
        let total = packed & 0xf_ffff_ffff;
        let info = StreamInfo {
            min_block,
            max_block,
            min_frame,
            max_frame,
            sample_rate: (packed >> 44) as u32,
            channels: (packed >> 41 & 7) as usize + 1,
            bit_depth: (packed >> 36 & 31) as u32 + 1,
            total: (total > 0).then_some(total),
            md5: md5.iter().any(|&byte| byte != 0).then(|| {
                let mut sum = [0; 16];
                sum.copy_from_slice(md5);
                sum
            }),
        };
        if info.bit_depth < 4 {
            return Err(Error::Malformed("a bit depth below 4"));
        }
        Ok(info)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeekPoint {
    /// The first sample of a frame.
    pub sample: u64,
    /// Bytes from the first frame to that one.
    pub offset: u64,
    pub samples: u16,
}

/// The points of a seek table, without placeholders.
pub fn seek_points(block: &[u8]) -> impl Iterator<Item = SeekPoint> + '_ {
    let points = block.chunks_exact(18).map(|point| {
        let number = |bytes: &[u8]| bytes.iter().fold(0, |n, &byte| n << 8 | u64::from(byte));
        SeekPoint {
            sample: number(&point[..8]),
            offset: number(&point[8..16]),
            samples: number(&point[16..]) as u16,
        }
    });
    points.filter(|point| point.sample != u64::MAX)
}

/// A Vorbis comment: `NAME=value` fields, in UTF-8 if they are as they should be.
#[derive(Clone, Copy, Debug)]
pub struct Comments<'a> {
    pub vendor: &'a [u8],
    /// How many fields it says there are.
    pub count: u32,
    fields: &'a [u8],
}

impl<'a> Comments<'a> {
    pub fn parse(block: &'a [u8]) -> Result<Comments<'a>> {
        let mut fields = Fields(block);
        let length = fields.little()?;
        let vendor = fields.bytes(length as usize)?;
        Ok(Comments {
            vendor,
            count: fields.little()?,
            fields: fields.0,
        })
    }

    /// The fields that are there, which can be fewer than [`Comments::count`].
    pub fn fields(&self) -> impl Iterator<Item = &'a [u8]> {
        let mut fields = Fields(self.fields);
        (0..self.count).map_while(move |_| {
            let length = fields.little().ok()?;
            fields.bytes(length as usize).ok()
        })
    }

    /// The first value with this name, which has no case.
    pub fn get(&self, name: &str) -> Option<&'a [u8]> {
        self.fields().find_map(|field| {
            let (start, value) = field.split_at_checked_(name.len())?;
            let value = value.strip_prefix(b"=")?;
            start.eq_ignore_ascii_case(name.as_bytes()).then_some(value)
        })
    }

    /// The speakers, where they are not those of [`default_mask`] (8.6.2).
    pub fn channel_mask(&self) -> Option<u32> {
        let value = self.get("WAVEFORMATEXTENSIBLE_CHANNEL_MASK")?;
        let value = std::str::from_utf8(value).ok()?.trim();
        let digits = value.strip_prefix("0x").or(value.strip_prefix("0X"))?;
        u32::from_str_radix(digits, 16).ok()
    }
}

/// `split_at_checked` is newer than the oldest compiler this is for.
trait SplitAt {
    fn split_at_checked_(&self, at: usize) -> Option<(&[u8], &[u8])>;
}

impl SplitAt for [u8] {
    fn split_at_checked_(&self, at: usize) -> Option<(&[u8], &[u8])> {
        (at <= self.len()).then(|| self.split_at(at))
    }
}

/// The `dwChannelMask` of a WAVE file for so many channels (RFC 9639, 9.1.3). The
/// surround channels of 5.0 and 5.1 are back speakers in it.
pub fn default_mask(channels: usize) -> u32 {
    const MASKS: [u32; MAX_CHANNELS] = [0x4, 0x3, 0x7, 0x33, 0x37, 0x3f, 0x70f, 0x63f];
    let mask = channels.checked_sub(1).and_then(|i| MASKS.get(i));
    mask.copied().unwrap_or(0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Picture<'a> {
    pub kind: u32,
    /// `-->` if the data is a link.
    pub media_type: &'a [u8],
    pub description: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub color_depth: u32,
    pub colors: u32,
    pub data: &'a [u8],
}

impl<'a> Picture<'a> {
    pub fn parse(block: &'a [u8]) -> Result<Picture<'a>> {
        let mut fields = Fields(block);
        Ok(Picture {
            kind: fields.number(4)? as u32,
            media_type: fields.string()?,
            description: fields.string()?,
            width: fields.number(4)? as u32,
            height: fields.number(4)? as u32,
            color_depth: fields.number(4)? as u32,
            colors: fields.number(4)? as u32,
            data: fields.string()?,
        })
    }

    pub fn kind_name(&self) -> &'static str {
        const NAMES: [&str; 21] = [
            "other",
            "PNG file icon",
            "file icon",
            "front cover",
            "back cover",
            "liner notes",
            "media label",
            "lead artist",
            "artist",
            "conductor",
            "band or orchestra",
            "composer",
            "lyricist",
            "recording location",
            "during recording",
            "during performance",
            "screen capture",
            "bright colored fish",
            "illustration",
            "band logotype",
            "publisher logotype",
        ];
        NAMES.get(self.kind as usize).copied().unwrap_or("reserved")
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CueSheet<'a> {
    /// Padded with zeros.
    pub catalog: &'a [u8],
    pub lead_in: u64,
    pub is_cd: bool,
    pub tracks: Vec<CueTrack<'a>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CueTrack<'a> {
    /// In samples from the start.
    pub offset: u64,
    /// 170 on a CD and 255 elsewhere is the end.
    pub number: u8,
    pub isrc: &'a [u8],
    pub is_audio: bool,
    pub pre_emphasis: bool,
    /// Numbers, and offsets from that of the track.
    pub indexes: Vec<(u8, u64)>,
}

impl<'a> CueSheet<'a> {
    pub fn parse(block: &'a [u8]) -> Result<CueSheet<'a>> {
        let mut fields = Fields(block);
        let catalog = fields.bytes(128)?;
        let lead_in = fields.number(8)?;
        let is_cd = fields.bytes(259)?[0] & 0x80 != 0;
        let count = fields.number(1)?;
        let mut tracks = Vec::new();
        for _ in 0..count {
            let offset = fields.number(8)?;
            let number = fields.number(1)? as u8;
            let isrc = fields.bytes(12)?;
            let flags = fields.bytes(14)?[0];
            let count = fields.number(1)?;
            let mut indexes = Vec::new();
            for _ in 0..count {
                let offset = fields.number(8)?;
                indexes.push((fields.number(1)? as u8, offset));
                fields.bytes(3)?;
            }
            tracks.push(CueTrack {
                offset,
                number,
                isrc,
                is_audio: flags & 0x80 == 0,
                pre_emphasis: flags & 0x40 != 0,
                indexes,
            });
        }
        Ok(CueSheet {
            catalog,
            lead_in,
            is_cd,
            tracks,
        })
    }
}

/// What a container says about its frames: the metadata blocks of a FLAC file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub info: StreamInfo,
    /// See [`Comments::channel_mask`].
    pub channel_mask: Option<u32>,
}

impl Config {
    /// Parses metadata blocks, with the signature `fLaC` of a file (Matroska, Ogg)
    /// or without, or in a whole `dfLa` box (CAF). That of an MP4 file is without its
    /// header: its contents start with the four bytes of version and flags. In the
    /// format of WAVE and AVI files there is STREAMINFO alone, without a header.
    pub fn parse(private: &[u8]) -> Result<Config> {
        if private.len() == StreamInfo::LENGTH {
            let info = StreamInfo::parse(private)?;
            return Ok(Config {
                info,
                channel_mask: None,
            });
        }
        let private = match private.get(4..8) {
            Some(b"dfLa") => private.get(12..).unwrap_or_default(),
            _ => private,
        };
        let mut info = None;
        let mut channel_mask = None;
        for (header, block) in blocks(private.strip_prefix(b"fLaC").unwrap_or(private)) {
            match header.kind {
                BlockKind::StreamInfo if info.is_none() => info = Some(StreamInfo::parse(block)?),
                BlockKind::VorbisComment => {
                    let comments = Comments::parse(block).ok();
                    channel_mask = channel_mask.or(comments.and_then(|c| c.channel_mask()));
                }
                _ => {}
            }
        }
        let info = info.ok_or(Error::Malformed("no STREAMINFO"))?;
        Ok(Config { info, channel_mask })
    }
}

/// The metadata blocks of a slice, up to the last or what is none.
pub fn blocks(mut data: &[u8]) -> impl Iterator<Item = (BlockHeader, &[u8])> {
    let mut last = false;
    std::iter::from_fn(move || {
        let (header, rest) = data.split_at_checked_(BlockHeader::LENGTH)?;
        let header = BlockHeader::parse(header.try_into().ok()?).ok()?;
        if last {
            return None;
        }
        last = header.last;
        let (block, rest) = rest.split_at_checked_(header.length as usize)?;
        data = rest;
        Some((header, block))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn comments(fields: &[&str], count: u32) -> Vec<u8> {
        let mut block = b"\x03\0\0\0abc".to_vec();
        block.extend(count.to_le_bytes());
        for field in fields {
            block.extend((field.len() as u32).to_le_bytes());
            block.extend(field.as_bytes());
        }
        block
    }

    #[test]
    fn comments_end_where_the_block_does() {
        let block = comments(&["Title=x", "title=y", "novalue"], u32::MAX);
        let parsed = Comments::parse(&block).unwrap();
        assert_eq!(parsed.vendor, b"abc");
        assert_eq!(parsed.fields().count(), 3);
        assert_eq!(parsed.get("TITLE"), Some(&b"x"[..]));
        assert_eq!(parsed.get("novalue"), None);
        let parsed = Comments::parse(&block[..block.len() - 1]).unwrap();
        assert_eq!(parsed.fields().count(), 2);
        assert!(Comments::parse(&block[..8]).is_err());
    }

    /// The examples of RFC 9639, 8.6.2.
    #[test]
    fn channel_masks() {
        for (value, mask) in [
            ("0x8", Some(0x8)),
            ("0X5003", Some(0x5003)),
            ("0x0012104", Some(0x12104)),
            ("0x0", Some(0)),
            ("63", None),
            ("0x", None),
        ] {
            let field = format!("WaveFormatExtensible_Channel_Mask={value}");
            let block = comments(&[&field], 1);
            assert_eq!(Comments::parse(&block).unwrap().channel_mask(), mask);
        }
    }

    #[test]
    fn seek_points_without_placeholders() {
        let mut block = vec![0; 18];
        block[7] = 9;
        block[15] = 5;
        block[16] = 1;
        block.extend([0xff; 18]);
        block.extend([0; 7]);
        let points: Vec<_> = seek_points(&block).collect();
        let point = SeekPoint {
            sample: 9,
            offset: 5,
            samples: 256,
        };
        assert_eq!(points, [point]);
    }

    #[test]
    fn cue_sheets_and_pictures() {
        let mut block = vec![0; 128 + 8 + 259 + 1];
        block[0] = b'7';
        block[136] = 0x80;
        block[395] = 2;
        block.extend([0, 0, 0, 0, 0, 0, 2, 76, 1]);
        block.extend(*b"ABCDEFGHIJKL");
        block.extend([0x40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        block.extend([0, 0, 0, 0, 0, 0, 0, 7, 1, 0, 0, 0]);
        block.extend([0, 0, 0, 0, 0, 0, 9, 0, 170]);
        block.extend([0; 27]);
        let sheet = CueSheet::parse(&block).unwrap();
        assert!(sheet.is_cd && sheet.tracks.len() == 2);
        let track = &sheet.tracks[0];
        assert!(track.is_audio && track.pre_emphasis);
        assert_eq!((track.offset, track.number), (588, 1));
        assert_eq!(track.indexes, [(1, 7)]);
        assert_eq!(sheet.tracks[1].number, 170);
        assert!(CueSheet::parse(&block[..block.len() - 1]).is_err());

        let mut block = vec![0, 0, 0, 3, 0, 0, 0, 3];
        block.extend(*b"-->\0\0\0\x01d");
        block.extend([
            0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 24, 0, 0, 0, 0, 0, 0, 0, 2, 8, 9,
        ]);
        let picture = Picture::parse(&block).unwrap();
        assert_eq!(picture.kind_name(), "front cover");
        assert_eq!(
            (picture.media_type, picture.description),
            (&b"-->"[..], &b"d"[..])
        );
        assert_eq!(
            (picture.width, picture.height, picture.data),
            (1, 2, &[8, 9][..])
        );
        // A length that goes past the block.
        block[7] = 0xff;
        assert!(Picture::parse(&block).is_err());
    }
}
