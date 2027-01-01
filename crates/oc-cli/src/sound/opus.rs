//! Opus in Ogg, Matroska, MP4 and MPEG-TS.

use std::cell::Cell;
use std::rc::Rc;

use oc_opus::{AccessUnit, Decoder, Head, MOST_SAMPLES};

use super::packets::{Packets, Source};
use super::pages::{headers, Mapping, Note, Pages};
use super::track::{Codec, Track};

/// The rate of everything that is decoded.
pub const RATE: u32 = 48_000;
/// The longest packet per channel.
pub const LONGEST: u32 = MOST_SAMPLES as u32;
/// So much is made up where packets are missing, at most.
const LONGEST_GAP: i64 = 2 * RATE as i64;

pub struct Opus {
    decoder: Decoder,
    /// For each channel of a WAVE file, which one of these it is.
    order: Vec<usize>,
    /// Of Ogg files, whose pages say what is to be heard.
    pages: Option<Rc<Cell<Note>>>,
    /// Of the stream in an Ogg file: packets that are no sound yet, samples to drop,
    /// and the position of the next sample.
    headers: u32,
    skip: usize,
    position: Option<i64>,
    decoded: Vec<f32>,
}

const MAPPING: Mapping = Mapping {
    starts: oc_opus::is_head,
    samples: |packet| oc_opus::samples(packet).unwrap_or(0) as u32,
};

/// An Ogg file whose first stream that can be played is Opus (RFC 7845).
pub fn ogg(mut source: Box<dyn Source>) -> Result<Result<Track, Box<dyn Source>>, String> {
    let found = headers(&mut source, MAPPING.starts, 1);
    let Some(packets) = found.map_err(|error| format!("reading: {error}"))? else {
        return Ok(Err(source));
    };
    let head = Head::parse(&packets[0]).map_err(|error| error.to_string())?;
    let pages = Pages::new(source, MAPPING);
    let note = pages.note();
    let mut track = track(head, "Ogg", Packets::of_pages(pages));
    if let Codec::Opus(opus) = &mut track.codec {
        opus.pages = Some(note);
    }
    Ok(Ok(track))
}

/// A track of a container that says itself what is to be heard.
pub fn track(head: Head, container: &'static str, packets: Packets) -> Track {
    let (order, mask) = head.wave_order();
    let channels = head.channels;
    Track {
        codec: Codec::Opus(Box::new(Opus {
            decoder: Decoder::new(head),
            order,
            pages: None,
            headers: 0,
            skip: 0,
            position: None,
            decoded: Vec::new(),
        })),
        container,
        channels,
        sample_rate: RATE,
        mask,
        skip: 0,
        length: None,
        packets,
    }
}

/// What the PES packets of a transport stream decode to.
pub struct FromTs {
    pub channels: usize,
    pub samples: Vec<f32>,
    /// What was wrong with the first damaged access unit, and how many there are.
    pub first_error: Option<String>,
    pub damaged: u64,
}

/// Decodes a stream of a transport stream with these descriptors.
pub fn from_ts<'a>(
    descriptors: &[u8],
    packets: impl Iterator<Item = &'a [u8]>,
) -> Result<FromTs, String> {
    let head = Head::parse_descriptors(descriptors).map_err(|error| error.to_string())?;
    let channels = head.channels;
    let mut track = track(head, "MPEG-TS", Packets::none());
    let Codec::Opus(opus) = &mut track.codec else {
        unreachable!("the codec of this track");
    };
    let mut result = FromTs {
        channels,
        samples: Vec::new(),
        first_error: None,
        damaged: 0,
    };
    for mut rest in packets {
        while !rest.is_empty() {
            let start = result.samples.len();
            let unit = AccessUnit::parse(rest).map_err(|error| error.to_string());
            let decoded = unit.and_then(|(unit, after)| {
                rest = after;
                opus.decode(unit.packet, &mut result.samples)?;
                let frames = (result.samples.len() - start) / channels;
                let end = frames.saturating_sub(unit.end_trim);
                result.samples.truncate(start + end * channels);
                let skip = unit.start_trim.min(end) * channels;
                result.samples.drain(start..start + skip);
                Ok(())
            });
            if let Err(error) = decoded {
                // Nobody knows where the next one starts.
                rest = &[];
                result.damaged += 1;
                result.first_error.get_or_insert(error);
            }
        }
    }
    Ok(result)
}

impl Opus {
    pub fn head(&self) -> &Head {
        self.decoder.head()
    }

    /// Decodes a packet and adds what is to be heard of it to `out`.
    pub fn decode(&mut self, packet: &[u8], out: &mut Vec<f32>) -> Result<(), String> {
        self.decoded.clear();
        let result = match self.pages.clone() {
            Some(note) => self.decode_ogg(packet, note.get()),
            None => self.decode_packet(packet).map(|_| ()),
        };
        let channels = self.order.len();
        if channels > 0 {
            let frames = self.decoded.chunks_exact(channels);
            out.extend(frames.flat_map(|frame| self.order.iter().map(|&c| frame[c])));
        }
        result
    }

    fn decode_packet(&mut self, packet: &[u8]) -> Result<usize, String> {
        let result = self.decoder.decode(packet, &mut self.decoded);
        result.map_err(|error| error.to_string())
    }

    fn decode_ogg(&mut self, packet: &[u8], note: Note) -> Result<(), String> {
        if oc_opus::is_head(packet) {
            return self.start(packet, note);
        }
        if self.headers > 0 {
            // The comments.
            self.headers -= 1;
            return Ok(());
        }
        // Where this packet belongs. The last page may end in the middle of it, and
        // is right about its start only if nothing else can be.
        let start = note.page_end.filter(|_| !note.last_page);
        let start = start.map(|end| end - note.rest_of_page as i64);
        let position = match (self.position, start) {
            (Some(position), Some(start)) if note.lost => {
                let missing = start - position;
                if (1..=LONGEST_GAP).contains(&missing) {
                    self.fill(missing as usize, packet);
                }
                start
            }
            (Some(position), _) => position,
            (None, start) => start.unwrap_or(0),
        };
        let samples = MAPPING.samples;
        // Also if the packet turns out to be damaged.
        self.position = Some(position + i64::from(samples(packet)));
        let result = self.decode_packet(packet);

        let channels = self.decoder.head().channels;
        if let (true, Some(end)) = (note.last_page, note.page_end) {
            let over = (self.position.unwrap_or(end) - end).max(0) as usize;
            let left = self.decoded.len().saturating_sub(over.saturating_mul(channels));
            self.decoded.truncate(left);
        }
        let skipped = self.skip.min(self.decoded.len() / channels);
        self.skip -= skipped;
        self.decoded.drain(..skipped * channels);
        result.map(|_| ())
    }

    /// The first packet of a stream.
    fn start(&mut self, packet: &[u8], note: Note) -> Result<(), String> {
        let head = Head::parse(packet).map_err(|error| error.to_string())?;
        if note.restart {
            if head.channels != self.decoder.head().channels {
                return Err("unsupported: a chained Ogg stream with other channels".into());
            }
            self.order = head.wave_order().0;
            self.decoder = Decoder::new(head);
        }
        self.headers = 1;
        self.skip = self.decoder.head().pre_skip.into();
        self.position = None;
        Ok(())
    }

    /// Makes up what is missing before a packet.
    fn fill(&mut self, samples: usize, next: &[u8]) {
        let channels = self.decoder.head().channels;
        let start = self.decoded.len();
        let mut left = samples;
        while left > MOST_SAMPLES {
            left -= self.decoder.conceal(MOST_SAMPLES, &mut self.decoded);
        }
        self.decoder.recover(left, next, &mut self.decoded);
        self.decoded.truncate(start + samples * channels);
    }
}
