//! Vorbis in Ogg and Matroska.

use std::cell::Cell;
use std::rc::Rc;

use oc_vorbis::{Decoder, Info};

use super::packets::{Packets, Source};
use super::pages::{headers, Mapping, Note, Pages};
use super::track::{Codec, Track};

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
}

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
            samples: |_| 0,
        },
    );
    let note = pages.note();
    let packets = Packets::of_pages(pages);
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
    let order = match oc_vorbis::wave_output_order(info.channels) {
        [] => (0..info.channels).collect(),
        order => order.to_vec(),
    };
    Ok(Track {
        codec: Codec::Vorbis(Box::new(Vorbis {
            decoder,
            info,
            order,
            pages: None,
            headers: 0,
            decoded: 0,
            start: None,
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

impl Vorbis {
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
        }
        let samples = self.decoder.decode_packet(packet);
        let mut samples = samples.map_err(|error| error.to_string())?;
        if self.headers > 0 {
            self.headers -= 1;
            let format = |info: Info| (info.channels, info.sample_rate);
            if self.decoder.info().map(format) != Some(format(self.info)) {
                let error = "unsupported: a chained Ogg stream with different parameters";
                return Err(error.into());
            }
            return Ok(());
        }
        let channels = self.info.channels;
        self.decoded += (samples.len() / channels) as i64;
        if let Some((note, end)) = note.and_then(|note| Some((note, note.page_end?))) {
            if note.last_page {
                // The last block is longer than what was encoded.
                let over = self.start.unwrap_or(0) + self.decoded - end;
                let over = usize::try_from(over).unwrap_or(0).saturating_mul(channels);
                samples.truncate(samples.len().saturating_sub(over));
            } else if !note.more && self.start.is_none() {
                self.start = Some((end - self.decoded).max(0));
            }
        }
        let frames = samples.chunks_exact(channels);
        out.extend(frames.flat_map(|frame| self.order.iter().map(|&c| frame[c])));
        Ok(())
    }
}
