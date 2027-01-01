//! MPEG audio (Layers I, II and III) in files of its own and in other containers.

use std::io;
use std::ops::Range;

use oc_mp3::gapless::{self, Gapless};
use oc_mp3::header::{FrameHeader, Layer, Version};
use oc_mp3::{is_metadata_frame, next_frame, Decoder};

use super::output::{Format, Writer};
use super::packets::{Finder, Found, Packets, Position};
use super::track::{Codec, Track};
use super::{play_codec, Held, Played, Player, Span, Step};

/// Samples per channel of the longest frame.
pub const LONGEST: u32 = 1152;

/// More than the longest frame and the start of the next one.
const AHEAD: usize = 8 << 10;

pub struct Mpeg {
    /// Of the first frame.
    format: Format,
    layer: Layer,
    is_trimmed: bool,
}

/// What all frames of a stream have in common.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Kind {
    version: Version,
    layer: Layer,
    sample_rate: u32,
    channels: usize,
}

impl Kind {
    fn of(header: &FrameHeader) -> Kind {
        Kind {
            version: header.version,
            layer: header.layer,
            sample_rate: header.sample_rate,
            channels: header.channels,
        }
    }
}

fn format_of(header: &FrameHeader) -> Format {
    Format {
        channels: header.channels as u16,
        sample_rate: header.sample_rate,
        bits: None,
        mask: 0,
    }
}

/// A frame at or after `from`, and where it is. One of another kind than `kind` counts
/// only if one like it follows, as any two bytes could look like a header.
fn find(data: &[u8], mut from: usize, kind: Option<Kind>) -> Option<(usize, FrameHeader)> {
    while let Some(frame) = next_frame(data, from) {
        let (at, header) = (frame.offset, frame.header);
        let this = Kind::of(&header);
        let end = at + header.frame_len;
        // Where the one after it can be: some files have a few bytes too many or few.
        let mut next = (end - 4..end + 4).filter_map(|at| FrameHeader::parse(data.get(at..)?));
        let is_last = end + 4 > data.len();
        if kind == Some(this)
            || next.any(|next| Kind::of(&next) == this)
            || (kind.is_none() && is_last)
        {
            return Some((at, header));
        }
        from = at + 1;
    }
    None
}

/// Where the first frame is in the start of a file.
pub fn first_frame(head: &[u8]) -> Option<usize> {
    find(head, 0, None).map(|(at, _)| at)
}

/// The frames in bytes that a container cuts wherever it likes.
struct Frames {
    bytes: Packets,
    start: Position,
    packet: Vec<u8>,
    /// What was read and not used yet is `data[at..]`.
    data: Vec<u8>,
    at: usize,
    ended: bool,
    read: u64,
    kind: Option<Kind>,
    /// The first frames can have facts in place of sound.
    begun: bool,
    gapless: Option<Gapless>,
    damaged: bool,
}

impl Frames {
    fn new(bytes: Packets, start: Position) -> Frames {
        Frames {
            start,
            bytes,
            packet: Vec::new(),
            data: Vec::new(),
            at: 0,
            ended: false,
            read: 0,
            kind: None,
            begun: false,
            gapless: None,
            damaged: false,
        }
    }

    /// Reads until there are `size` bytes, or all.
    fn fill(&mut self, size: usize) -> io::Result<()> {
        while !self.ended && self.data.len() - self.at < size {
            if self.at > 64 << 10 {
                self.data.drain(..self.at);
                self.at = 0;
            }
            self.ended = self.bytes.advance(&mut self.packet)?.is_none();
            if self.ended {
                break;
            }
            self.read += self.packet.len() as u64;
            if self.bytes.problem.take().is_some() {
                self.damaged = true;
            } else {
                self.data.extend_from_slice(&self.packet);
            }
        }
        Ok(())
    }

    /// Where in `data` the next frame with sound is, and its header.
    fn next_frame(&mut self) -> io::Result<Option<(Range<usize>, FrameHeader)>> {
        loop {
            self.fill(4 * AHEAD)?;
            let found = find(&self.data, self.at, self.kind);
            // Near the end of what is there, more of it could change the answer.
            let sure = match self.ended {
                true => self.data.len(),
                false => self.data.len() - 2 * AHEAD,
            };
            let Some((at, header)) = found.filter(|&(at, _)| at < sure) else {
                if self.ended {
                    self.at = self.data.len();
                    return Ok(None);
                }
                self.at = sure;
                continue;
            };
            // The last one may be cut off.
            self.at = (at + header.frame_len).min(self.data.len());
            self.kind = Some(Kind::of(&header));
            if !self.begun {
                let frame = next_frame(&self.data, at).filter(is_metadata_frame);
                if let Some(frame) = frame {
                    self.gapless = self.gapless.or_else(|| gapless::parse(&frame));
                    continue;
                }
                self.begun = true;
            }
            return Ok(Some((at..self.at, header)));
        }
    }

    /// Goes back to the start.
    fn rewind(&mut self) -> io::Result<()> {
        self.bytes.return_to(&self.start)?;
        self.data.clear();
        (self.at, self.ended, self.begun, self.kind) = (0, false, false, None);
        Ok(())
    }
}

impl Finder for Frames {
    fn next(&mut self, packet: &mut Vec<u8>) -> io::Result<Option<Found>> {
        packet.clear();
        let Some((place, header)) = self.next_frame()? else {
            return Ok(None);
        };
        packet.extend_from_slice(&self.data[place]);
        Ok(Some(Found {
            samples: header.samples_per_frame as u32,
            ..Found::default()
        }))
    }

    fn is_damaged(&self) -> bool {
        self.damaged
    }
}

/// A track of these bytes, which are looked through once to know how much sound they
/// have. `None` if they are hardly MPEG audio.
pub fn open(mut bytes: Packets, container: &'static str) -> Result<Option<Track>, String> {
    let failed = |error: io::Error| format!("reading: {error}");
    if bytes.are_larger_than_the_file().map_err(failed)? {
        return Err(super::TOO_LARGE.into());
    }
    let missing = bytes.missing;
    let start = bytes
        .position()
        .ok_or("MPEG audio that can only be read once")?;
    let mut frames = Frames::new(bytes, start);
    let mut first = None;
    let (mut samples, mut used) = (0u64, 0u64);
    while let Some((place, header)) = frames.next_frame().map_err(failed)? {
        first.get_or_insert(header);
        samples += header.samples_per_frame as u64;
        used += place.len() as u64;
    }
    let Some(header) = first.filter(|_| used >= frames.read / 20) else {
        return Ok(None);
    };
    frames.damaged |= used < frames.read / 2 || frames.bytes.is_left_out();
    frames.rewind().map_err(failed)?;

    let trims = frames
        .gapless
        .map(|found| (found.skip_start(), found.skip_end()));
    let (skip, end) = trims.unwrap_or_default();
    let format = format_of(&header);
    let mut packets = Packets::of_finder(Box::new(frames));
    packets.missing = missing;
    Ok(Some(Track {
        codec: Codec::Mpeg(Mpeg {
            format,
            layer: header.layer,
            is_trimmed: trims.is_some(),
        }),
        container,
        channels: header.channels,
        sample_rate: header.sample_rate,
        mask: 0,
        skip: skip as u64,
        length: Some(samples.saturating_sub((skip + end) as u64)),
        packets,
    }))
}

impl Mpeg {
    pub fn name(&self) -> String {
        match self.layer {
            Layer::Layer3 => "MP3".into(),
            layer => format!("MPEG audio Layer {}", layer.number()),
        }
    }

    /// Whether the stream says itself where its sound starts and ends.
    pub fn is_trimmed(&self) -> bool {
        self.is_trimmed
    }

    /// Decodes all frames. Those of another format go to files of their own.
    pub(super) fn play(
        &self,
        packets: &mut Packets,
        span: &mut Span,
        writer: &mut Writer,
    ) -> Result<Played, String> {
        let mut stream = Stream {
            decoder: Decoder::new(),
            format: self.format,
        };
        play_codec(&mut stream, packets, span, writer)
    }
}

struct Stream {
    decoder: Decoder,
    format: Format,
}

impl Player<f32> for Stream {
    /// The sample rate and the channels.
    type Key = (u32, u16);
    /// [`find`] has looked for a second frame already.
    const SURE: usize = 1;

    fn decode(&mut self, frame: &[u8], out: &mut Vec<f32>) -> Result<Step<(u32, u16)>, String> {
        let header = FrameHeader::parse(frame).ok_or("no frame header")?;
        let new = format_of(&header);
        if !new.is_same(&self.format) {
            return Ok(Step::Other((new.sample_rate, new.channels)));
        }
        let samples = self.decoder.decode_frame(frame);
        out.extend(samples.map_err(|error| error.to_string())?);
        Ok(Step::Done(frame.len()))
    }

    fn follow(&mut self, frames: &[Held]) -> Result<Format, String> {
        let header = frames
            .first()
            .and_then(|first| FrameHeader::parse(&first.packet));
        self.format = format_of(&header.ok_or("no frame header")?);
        // The first frames can need data of those before them, which are not there.
        self.decoder = Decoder::new();
        Ok(self.format)
    }

    fn channels(&self) -> usize {
        self.format.channels.into()
    }

    fn length(&self) -> u32 {
        LONGEST
    }
}
