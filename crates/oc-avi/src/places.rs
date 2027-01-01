//! Where the sound of a file is, without reading the file into memory. OpenDML files
//! with several parts and files that were cut off are fine here.

use std::io::{self, Read, Seek, SeekFrom};

use super::*;

/// The first sound of a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sound {
    /// `wFormatTag`, of `WAVE_FORMAT_EXTENSIBLE` the one inside.
    pub format_tag: u16,
    pub sample_rate: u32,
    pub channels: u32,
    pub codec: Codec,
    /// See [`Track::codec_tag`].
    pub codec_tag: String,
    /// See [`Track::format`] and [`Track::extradata`].
    pub format: Vec<u8>,
    pub extradata: Vec<u8>,
    /// Offset and size of each chunk.
    pub places: Vec<(u64, u32)>,
    /// The file ends before one of its parts does.
    pub cut: bool,
}

/// The largest list of headers that is read.
const MAX_HEADERS: u64 = 16 << 20;

/// The most chunks of sound: each has a place in memory, whatever its size.
const MAX_PLACES: usize = 1 << 24;

/// Finds the sound of a file, or nothing if it is not AVI or has none.
pub fn find_sound(source: &mut (impl Read + Seek)) -> Result<Option<Sound>> {
    let failed = |error: io::Error| Error::Io(error.to_string());
    let length = source.seek(SeekFrom::End(0)).map_err(failed)?;
    let mut walk = Walk {
        source,
        length,
        number: None,
        sound: None,
        has_headers: false,
        cut: false,
    };
    let mut at = 0;
    while let Some((id, body, size)) = walk.chunk(at, length)? {
        let form = walk.bytes(body, length)?;
        let is_first = at == 0;
        if id != CHUNK_RIFF || form != Some(if is_first { FORM_AVI } else { FORM_AVIX }) {
            break;
        }
        walk.list(body + 4, (body + size).min(length), 0)?;
        at = body + size + (size & 1);
    }
    let cut = walk.cut;
    Ok(walk.sound.map(|sound| Sound { cut, ..sound }))
}

struct Walk<'a, R> {
    source: &'a mut R,
    length: u64,
    /// The stream of the sound.
    number: Option<u32>,
    sound: Option<Sound>,
    /// A file has one list of headers.
    has_headers: bool,
    cut: bool,
}

impl<R: Read + Seek> Walk<'_, R> {
    /// Name, place and size of the chunk at `at`, if it starts before `end`.
    fn chunk(&mut self, at: u64, end: u64) -> Result<Option<([u8; 4], u64, u64)>> {
        let Some(head) = self.bytes::<8>(at, end)? else {
            self.cut |= at + 4 <= end;
            return Ok(None);
        };
        let [id @ .., a, b, c, d] = head;
        let size = u64::from(u32::from_le_bytes([a, b, c, d]));
        self.cut |= at + 8 + size > self.length;
        Ok(Some((id, at + 8, size)))
    }

    fn bytes<const N: usize>(&mut self, at: u64, end: u64) -> Result<Option<[u8; N]>> {
        if at + N as u64 > end {
            return Ok(None);
        }
        let mut bytes = [0; N];
        let read = self.source.seek(SeekFrom::Start(at));
        read.and_then(|_| self.source.read_exact(&mut bytes))
            .map_err(|error| Error::Io(error.to_string()))?;
        Ok(Some(bytes))
    }

    fn list(&mut self, mut at: u64, end: u64, depth: usize) -> Result<()> {
        while let Some((id, body, size)) = self.chunk(at, end)? {
            let stop = (body + size).min(end);
            at = body + size + (size & 1);
            if id == CHUNK_LIST && depth < MAX_LIST_DEPTH {
                match self.bytes(body, stop)? {
                    Some(FORM_HDRL) if !self.has_headers => {
                        self.has_headers = true;
                        if size > stop - body {
                            return Err(Error::Truncated("hdrl list"));
                        }
                        self.headers(body, size)?;
                    }
                    Some(FORM_MOVI | FORM_REC) => self.list(body + 4, stop, depth + 1)?,
                    _ => {}
                }
            } else if id[2..] == *b"wb" && id[..2].iter().all(u8::is_ascii_digit) {
                let number = u32::from(id[0] - b'0') * 10 + u32::from(id[1] - b'0');
                let (Some(wanted), Some(sound)) = (self.number, &mut self.sound) else {
                    continue;
                };
                if number == wanted && stop > body {
                    if sound.places.len() == MAX_PLACES {
                        return Err(Error::Unsupported("more than 2^24 chunks of sound"));
                    }
                    sound.places.push((body, (stop - body) as u32));
                }
            }
        }
        Ok(())
    }

    /// The list of headers, by way of the parser for files in memory.
    fn headers(&mut self, body: u64, size: u64) -> Result<()> {
        if size > MAX_HEADERS {
            return Err(Error::Unsupported("more than 16 MB of headers"));
        }
        let mut data = Vec::new();
        let read = self.source.seek(SeekFrom::Start(body - 8));
        read.and_then(|_| self.source.take(size + 8).read_to_end(&mut data))
            .map_err(|error| Error::Io(error.to_string()))?;
        // The index of the other parts is not needed: these are walked through.
        let mut lists = Vec::from([(12, data.len())]);
        while let Some((mut at, end)) = lists.pop() {
            while at + 8 <= end {
                let size = u32_le(&data, at + 4) as usize;
                let next = (at + 8).saturating_add(size).min(end);
                if data[at..at + 4] == CHUNK_INDX {
                    data[at..at + 4].copy_from_slice(&CHUNK_JUNK);
                } else if data[at..at + 4] == CHUNK_LIST {
                    lists.push((at + 12, next));
                }
                at = next + (next & 1);
            }
        }
        let Some(chunk) = next_chunk(&data, 0, data.len())? else {
            return Ok(());
        };
        let (_, tracks, _) = parse_hdrl(&data, &chunk)?;
        let is_sound = |track: &&Track| track.kind == TrackKind::Audio;
        let mut sounds = tracks.iter().filter(is_sound);
        let track = sounds.clone().find(|track| track.enabled);
        if let Some(track) = track.or_else(|| sounds.next()) {
            self.number = Some(track.number);
            self.sound = Some(Sound {
                format_tag: track.inner_format_tag(),
                sample_rate: track.sample_rate as u32,
                channels: track.channels,
                codec: track.codec,
                codec_tag: track.codec_tag.clone(),
                format: track.format.to_vec(),
                extradata: track.extradata.to_vec(),
                places: Vec::new(),
                cut: false,
            });
        }
        Ok(())
    }
}
