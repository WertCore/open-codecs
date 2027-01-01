//! Vorbis in Ogg and Matroska.

use std::cell::Cell;
use std::rc::Rc;

use oc_vorbis::{Decoder, Info};

use super::output::{Format, Writer};
use super::packets::{Packets, Source};
use super::pages::{headers, Mapping, Note, Pages};
use super::track::{Codec, Track};
use super::{play, Played, Span};

pub struct Vorbis {
    decoder: Decoder,
    info: Info,
    /// For each channel of a WAVE file, which one of these it is.
    order: Vec<usize>,
    /// Of Ogg files, whose pages say where the sound ends.
    pages: Option<Rc<Cell<Note>>>,
    /// Of the stream in an Ogg file: the headers that are still to come, the samples
    /// so far, and the position of the first one.
    headers: u32,
    decoded: i64,
    start: Option<i64>,
    /// The sound of a page after missing ones, and where that ends. Only all of it
    /// shows how much is missing.
    held: Option<(Vec<f32>, i64)>,
}

/// So many seconds of silence are put in the place of missing pages, at most.
const LONGEST_GAP: i64 = 2;

const HEADERS: u32 = 3;

fn starts(packet: &[u8]) -> bool {
    packet.starts_with(b"\x01vorbis")
}

/// An Ogg file whose first stream that can be played is Vorbis.
pub fn ogg(mut source: Box<dyn Source>) -> Result<Option<Track>, String> {
    let found = headers(&mut source, starts, HEADERS as usize);
    let Some(packets) = found.map_err(|error| format!("reading: {error}"))? else {
        return Ok(None);
    };
    let [identification, comment, setup] = &packets[..] else {
        return Err("the Vorbis headers are not all there".into());
    };
    let pages = Pages::new(
        source,
        Mapping {
            starts,
            // The channels and the sample rate.
            format: |packet| {
                let bytes = packet.get(11..16).unwrap_or_default();
                bytes
                    .iter()
                    .fold(0, |all, &byte| all << 8 | u64::from(byte))
            },
            samples: |_| 0,
        },
    );
    let note = pages.note();
    let packets = Packets::of_finder(Box::new(pages));
    let mut track = track([identification, comment, setup], "Ogg", packets)?;
    if let Codec::Vorbis(vorbis) = &mut track.codec {
        vorbis.pages = Some(note);
    }
    Ok(Some(track))
}

/// A track with these three headers.
pub fn track(
    headers: [&[u8]; 3],
    container: &'static str,
    packets: Packets,
) -> Result<Track, String> {
    let failed = |error: oc_vorbis::Error| format!("Vorbis headers: {error}");
    let [identification, comment, setup] = headers;
    let decoder = Decoder::from_headers(identification, comment, setup).map_err(failed)?;
    let info = decoder.info().ok_or("Vorbis headers without a format")?;
    Ok(Track {
        codec: Codec::Vorbis(Box::new(Vorbis {
            decoder,
            info,
            order: wave_order(info.channels),
            pages: None,
            headers: 0,
            decoded: 0,
            start: None,
            held: None,
        })),
        container,
        channels: info.channels,
        sample_rate: info.sample_rate,
        mask: 0,
        skip: 0,
        length: None,
        packets,
    })
}

fn wave_order(channels: usize) -> Vec<usize> {
    match oc_vorbis::wave_output_order(channels) {
        [] => (0..channels).collect(),
        order => order.to_vec(),
    }
}

impl Vorbis {
    /// Decodes all packets. Streams of another format go to files of their own.
    pub(super) fn play(
        &mut self,
        packets: &mut Packets,
        span: &mut Span,
        writer: &mut Writer,
    ) -> Result<Played, String> {
        let mut all = Played::default();
        loop {
            let (channels, longest) = (self.info.channels, self.longest());
            let decode =
                |packet: &[u8], out: &mut Vec<f32>| self.decode(packet, out).map(|()| packet.len());
            let played = play(
                packets,
                span,
                channels,
                longest,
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
                channels: self.info.channels as u16,
                sample_rate: self.info.sample_rate,
                bits: None,
                mask: 0,
            })?;
        }
    }

    /// The most samples per channel of a packet: half of the largest block.
    pub fn longest(&self) -> u32 {
        (self.info.blocksize_0.max(self.info.blocksize_1) / 2) as u32
    }

    /// Decodes a packet and adds what is to be heard of it to `out`.
    pub fn decode(&mut self, packet: &[u8], out: &mut Vec<f32>) -> Result<(), String> {
        let note = self.pages.as_ref().map(|note| note.get());
        if note.is_some() && starts(packet) {
            self.decoder = Decoder::new();
            self.headers = HEADERS;
            self.decoded = 0;
            self.start = None;
            self.held = None;
        }
        if let Some((samples, end)) = self.held.take() {
            if note.and_then(|note| note.page_end) == Some(end) {
                self.held = Some((samples, end));
            } else {
                // The last packet of that page was damaged.
                self.give_out(&samples, out);
            }
        }
        let samples = self.decoder.decode_packet(packet);
        let mut samples = samples.map_err(|error| error.to_string())?;
        if self.headers > 0 {
            self.headers -= 1;
            if let Some(info) = self.decoder.info() {
                self.info = info;
                self.order = wave_order(info.channels);
            }
            return Ok(());
        }
        let channels = self.info.channels;
        self.decoded += (samples.len() / channels) as i64;
        if let Some((note, end)) = note.and_then(|note| Some((note, note.page_end?))) {
            if note.lost {
                // If it was the first page, the stream probably began at 0.
                self.start.get_or_insert(0);
                self.held = Some((Vec::new(), end));
            }
            if let Some((held, _)) = &mut self.held {
                held.append(&mut samples);
                if note.more {
                    return Ok(());
                }
                samples = std::mem::take(held);
                self.held = None;
                let missing = end - self.start.unwrap_or(0) - self.decoded;
                let most = LONGEST_GAP * i64::from(self.info.sample_rate);
                if (1..=most).contains(&missing) {
                    out.resize(out.len() + missing as usize * channels, 0.0);
                    self.decoded += missing;
                }
            }
            if note.last_page {
                // The last block is longer than what was encoded.
                let over = self.start.unwrap_or(0) + self.decoded - end;
                let over = usize::try_from(over).unwrap_or(0).saturating_mul(channels);
                samples.truncate(samples.len().saturating_sub(over));
            } else if self.start.is_none() && !note.more {
                self.start = Some((end - self.decoded).max(0));
            }
        }
        self.give_out(&samples, out);
        Ok(())
    }

    /// Adds samples to `out` in the order of WAVE files.
    fn give_out(&self, samples: &[f32], out: &mut Vec<f32>) {
        let frames = samples.chunks_exact(self.info.channels);
        out.extend(frames.flat_map(|frame| self.order.iter().map(|&c| frame[c])));
    }
}
