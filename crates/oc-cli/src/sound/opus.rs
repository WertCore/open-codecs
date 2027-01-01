//! Opus in Ogg, Matroska, MP4 and MPEG-TS.

use std::cell::Cell;
use std::io::{self, Seek};
use std::rc::Rc;
use std::sync::atomic::Ordering;

use oc_opus::{AccessUnit, Decoder, Head, Loudness, MOST_SAMPLES};
use oc_ts::ElementaryStream;

use super::output::{Format, Writer};
use super::packets::{Finder, Found, Packets, Source};
use super::pages::{Mapping, Note, Pages};
use super::track::{Codec, Track};
use super::{play, Played, Span};

/// The rate of everything that is decoded.
pub const RATE: u32 = 48_000;
/// The longest packet per channel.
pub const LONGEST: u32 = MOST_SAMPLES as u32;
/// So many samples of all channels are made up where packets are missing, at most:
/// 2 seconds of 8 channels.
const LARGEST_GAP: i64 = 2 * 8 * RATE as i64;

pub struct Opus {
    decoder: Decoder,
    /// For each channel of a WAVE file, which one of these it is.
    order: Vec<usize>,
    /// The speakers of a WAVE file.
    mask: u32,
    /// Of Ogg files, whose pages say what is to be heard.
    pages: Option<Rc<Cell<Note>>>,
    /// Of transport streams: what to drop at the start of the packet.
    start_trim: Option<Rc<Cell<usize>>>,
    /// Of the stream in an Ogg file: packets that are no sound yet, samples to drop,
    /// and the position of the next sample.
    headers: u32,
    skip: usize,
    position: Option<i64>,
    /// What the sound is to be as loud as, and the gain in 1/256 dB that the first
    /// stream has for that.
    loudness: Option<Loudness>,
    gain: Option<i16>,
    decoded: Vec<f32>,
}

pub(super) const MAPPING: Mapping = Mapping {
    starts: oc_opus::is_head,
    // The channels: the rate is always the same.
    format: |head| head.get(9).copied().unwrap_or(0).into(),
    samples: |packet| oc_opus::samples(packet).unwrap_or(0) as u32,
};

/// The stream `serial` of an Ogg file (RFC 7845), which starts with `head`.
pub fn ogg(source: Box<dyn Source>, serial: u32, head: &[u8]) -> Result<Track, String> {
    let head = Head::parse(head).map_err(|error| error.to_string())?;
    let pages = Pages::new(source, serial, MAPPING);
    let note = pages.note();
    let mut track = track(head, "Ogg", Packets::of_finder(Box::new(pages)));
    if let Codec::Opus(opus) = &mut track.codec {
        opus.pages = Some(note);
    }
    Ok(track)
}

/// A track of a container that says itself what is to be heard.
pub fn track(head: Head, container: &'static str, packets: Packets) -> Track {
    let (order, mask) = head.wave_order();
    let channels = head.channels;
    Track {
        codec: Codec::Opus(Box::new(Opus {
            decoder: Decoder::new(head),
            order,
            mask,
            pages: None,
            start_trim: None,
            headers: 0,
            skip: 0,
            position: None,
            loudness: None,
            gain: None,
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

/// The access units of the PES packets of a transport stream.
struct Units {
    packets: ElementaryStream<Box<dyn Source>>,
    /// The packet with the next unit, and where that starts.
    packet: Vec<u8>,
    at: usize,
    start_trim: Rc<Cell<usize>>,
    /// The samples of the last unit, which a damaged one has as well.
    samples: u32,
    damaged: bool,
}

/// What a unit has before anything is known: 20 ms.
const USUAL: u32 = 960;

impl Units {
    fn new(packets: ElementaryStream<Box<dyn Source>>) -> Units {
        Units {
            packets,
            packet: Vec::new(),
            at: 0,
            start_trim: Rc::default(),
            samples: USUAL,
            damaged: false,
        }
    }

    fn rewind(&mut self) -> io::Result<()> {
        self.packet.clear();
        (self.at, self.samples, self.damaged) = (0, USUAL, false);
        self.packets.rewind()
    }
}

impl Finder for Units {
    fn next(&mut self, packet: &mut Vec<u8>) -> io::Result<Option<Found>> {
        packet.clear();
        self.start_trim.set(0);
        while self.at == self.packet.len() {
            self.at = 0;
            if !self.packets.next_packet(&mut self.packet)? {
                return Ok(None);
            }
        }
        let data = &self.packet[self.at..];
        let (unit, rest) = match AccessUnit::parse(data) {
            Ok(found) => found,
            Err(error) => {
                // Nobody knows where the next one starts.
                self.at = self.packet.len();
                self.damaged = true;
                return Ok(Some(Found {
                    samples: self.samples,
                    problem: Some(error.to_string()),
                    ..Found::default()
                }));
            }
        };
        self.at += data.len() - rest.len();
        packet.extend_from_slice(unit.packet);
        self.start_trim.set(unit.start_trim);
        self.samples = oc_opus::samples(unit.packet).map_or(self.samples, |s| s as u32);
        Ok(Some(Found {
            samples: self.samples,
            trim: unit.end_trim as i64,
            problem: None,
        }))
    }

    fn is_damaged(&self) -> bool {
        self.damaged || self.packets.damage().load(Ordering::Relaxed)
    }
}

/// A track of a transport stream with these descriptors, which is looked through once
/// to know how long it is.
pub fn ts(
    packets: ElementaryStream<Box<dyn Source>>,
    descriptors: &[u8],
) -> Result<Track, String> {
    let failed = |error: io::Error| format!("reading: {error}");
    let head = Head::parse_descriptors(descriptors).map_err(|error| error.to_string())?;
    let mut units = Units::new(packets);
    let (mut frames, mut packet) = (0, Vec::new());
    while let Some(found) = units.next(&mut packet).map_err(failed)? {
        let trim = units.start_trim.get() as u64 + found.trim as u64;
        frames += u64::from(found.samples).saturating_sub(trim);
    }
    units.rewind().map_err(failed)?;
    let start_trim = units.start_trim.clone();
    let mut track = track(head, "MPEG-TS", Packets::of_finder(Box::new(units)));
    track.length = Some(frames);
    if let Codec::Opus(opus) = &mut track.codec {
        opus.start_trim = Some(start_trim);
    }
    Ok(track)
}

impl Opus {
    pub fn head(&self) -> &Head {
        self.decoder.head()
    }

    /// Makes use of the R128 gains in the comments of Ogg files. Without one of the
    /// album that of the track counts.
    pub fn set_loudness(&mut self, loudness: Loudness) {
        self.loudness = Some(loudness);
    }

    /// The gain in dB that was found after [`Opus::set_loudness`].
    pub fn found_gain(&self) -> Option<f32> {
        self.gain.map(|gain| f32::from(gain) / 256.0)
    }

    fn comments(&mut self, packet: &[u8]) {
        let Some(loudness) = self.loudness else {
            return;
        };
        let gain = loudness.gain(packet);
        if let Some(gain) = gain.or_else(|| Loudness::Track.gain(packet)) {
            self.decoder.add_gain(gain);
            self.gain.get_or_insert(gain);
        }
    }

    /// Decodes all packets. Streams with other channels go to files of their own.
    pub(super) fn play(
        &mut self,
        packets: &mut Packets,
        span: &mut Span,
        writer: &mut Writer,
    ) -> Result<Played, String> {
        let mut all = Played::default();
        loop {
            let channels = self.order.len();
            let decode =
                |packet: &[u8], out: &mut Vec<f32>| self.decode(packet, out).map(|()| packet.len());
            let played = play(
                packets,
                span,
                channels,
                LONGEST,
                decode,
                |silent, samples| {
                    writer.silence(silent, samples.len())?;
                    writer.floats(samples)
                },
            )?;
            all.add(played);
            if !packets.changes_format() {
                return Ok(all);
            }
            let mut packet = Vec::new();
            packets.next(&mut packet)?;
            self.decode(&packet, &mut Vec::new())?;
            writer.next_part(Format {
                channels: self.order.len() as u16,
                sample_rate: RATE,
                bits: None,
                mask: self.mask,
            })?;
        }
    }

    /// Decodes a packet and adds what is to be heard of it to `out`.
    pub fn decode(&mut self, packet: &[u8], out: &mut Vec<f32>) -> Result<(), String> {
        self.decoded.clear();
        let result = match self.pages.clone() {
            Some(note) => self.decode_ogg(packet, note.get()),
            None => self.decode_packet(packet).map(|_| ()),
        };
        let trim = self.start_trim.as_ref().map_or(0, |trim| trim.take());
        let frames = self.decoded.chunks_exact(self.order.len()).skip(trim);
        out.extend(frames.flat_map(|frame| self.order.iter().map(|&c| frame[c])));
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
            self.headers -= 1;
            self.comments(packet);
            return Ok(());
        }
        // Where this packet belongs. The last page may end in the middle of it, which
        // does not matter if something is missing before it in any case.
        let start = note.page_end.map(|end| end - note.rest_of_page as i64);
        let start = start.filter(|&start| !note.last_page || self.position < Some(start));
        // If the first page is missing, the stream probably began at 0.
        let before = self.position.or(note.lost.then_some(0));
        let position = match (before, start) {
            (Some(position), Some(start)) if note.lost => {
                let missing = start - position;
                let channels = self.order.len() as i64;
                if (1..=LARGEST_GAP / channels).contains(&missing) {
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
            let left = self
                .decoded
                .len()
                .saturating_sub(over.saturating_mul(channels));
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
            (self.order, self.mask) = head.wave_order();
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
