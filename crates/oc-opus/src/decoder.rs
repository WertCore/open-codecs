//! Decodes what a container has: several streams in each packet, and the volume
//! (RFC 7845, sections 3 and 5.1).

use crate::head::{Head, Mapping};
use crate::math::exp2;
use crate::packet::{Packet, MOST_SAMPLES};
use crate::stream::StreamDecoder;
use crate::Error;

pub struct Decoder {
    head: Head,
    /// First those with two channels.
    streams: Vec<StreamDecoder>,
    /// What all samples are multiplied with, if it is not 1.
    gain: Option<f32>,
    /// The samples of each stream, for more than one of them.
    parts: Vec<Vec<f32>>,
    /// Those of the last packet, per channel.
    last: usize,
}

/// 10^(gain / (20 * 256)), or nothing for no gain.
fn factor(gain: i32) -> Option<f32> {
    (gain != 0).then(|| exp2(gain as f32 * (std::f32::consts::LOG2_10 / 5120.0)))
}

impl Decoder {
    pub fn new(head: Head) -> Decoder {
        let channels = |stream: usize| 1 + (stream < head.coupled) as usize;
        let streams: Vec<_> = (0..head.streams)
            .map(|stream| StreamDecoder::new(channels(stream)))
            .collect();
        Decoder {
            gain: factor(head.gain.into()),
            parts: vec![Vec::new(); streams.len()],
            streams,
            last: 960,
            head,
        }
    }

    pub fn head(&self) -> &Head {
        &self.head
    }

    /// Makes the sound louder or softer than the output gain of the header does, in
    /// steps of 1/256 dB.
    pub fn add_gain(&mut self, gain: i16) {
        self.gain = factor(i32::from(self.head.gain) + i32::from(gain));
    }

    /// Whether the last packet had numbers that no encoder writes.
    pub fn is_damaged(&self) -> bool {
        self.streams.iter().any(StreamDecoder::is_damaged)
    }

    /// Forgets all that was decoded, for packets from somewhere else.
    pub fn reset(&mut self) {
        self.streams.iter_mut().for_each(StreamDecoder::reset);
    }

    /// Decodes a packet and adds its samples, which are from -1 to 1 before the gain
    /// of the header, to the end of `out`: one of each channel, and then the next.
    /// Returns how many there are per channel. If the packet is not one, nothing
    /// changes.
    pub fn decode(&mut self, packet: &[u8], out: &mut Vec<f32>) -> Result<usize, Error> {
        // All have to be right before the first one is decoded.
        let mut rest = packet;
        let mut samples = None;
        for stream in 0..self.streams.len() {
            let part = self.next(stream, &mut rest)?;
            if *samples.get_or_insert(part.samples()) != part.samples() {
                return Err(Error::Malformed("streams of different durations"));
            }
        }
        let samples = samples.unwrap_or(0);
        self.last = samples;
        let mut rest = packet;
        if self.is_plain() {
            let part = self.next(0, &mut rest)?;
            let start = out.len();
            self.streams[0].decode_packet(&part, out);
            self.amplify(&mut out[start..]);
            return Ok(samples);
        }
        for stream in 0..self.streams.len() {
            let part = self.next(stream, &mut rest)?;
            self.parts[stream].clear();
            self.streams[stream].decode_packet(&part, &mut self.parts[stream]);
        }
        self.mix(samples, out);
        Ok(samples)
    }

    /// Makes up sound for a lost packet, as long as the one before.
    pub fn conceal_packet(&mut self, out: &mut Vec<f32>) -> usize {
        self.conceal(self.last, out)
    }

    /// Makes up sound for lost packets: `samples` of 48 kHz per channel, up to 120 ms
    /// and rounded up to 2.5 ms. Returns how many there are.
    pub fn conceal(&mut self, samples: usize, out: &mut Vec<f32>) -> usize {
        let samples = samples.min(MOST_SAMPLES).div_ceil(120) * 120;
        for (stream, part) in self.streams.iter_mut().zip(&mut self.parts) {
            part.clear();
            stream.conceal(samples, part);
        }
        self.mix(samples, out);
        samples
    }

    /// Like [`Self::conceal`], for what was lost right before the packet `next`, which
    /// can have a copy of some of it. `next` still has to be decoded after this.
    pub fn recover(&mut self, samples: usize, next: &[u8], out: &mut Vec<f32>) -> usize {
        let samples = samples.min(MOST_SAMPLES).div_ceil(120) * 120;
        let mut rest = next;
        for stream in 0..self.streams.len() {
            // Without the packet of a stream, its sound is made up.
            let packet = self.next(stream, &mut rest).ok();
            let part = &mut self.parts[stream];
            part.clear();
            self.streams[stream].recover_before(samples, packet.as_ref(), part);
        }
        self.mix(samples, out);
        samples
    }

    /// Takes the packet of a stream. Only the last one does not say how long it is.
    fn next<'a>(&self, stream: usize, rest: &mut &'a [u8]) -> Result<Packet<'a>, Error> {
        if stream + 1 == self.streams.len() {
            return Packet::parse(rest);
        }
        let (packet, after) = Packet::parse_delimited(rest)?;
        *rest = after;
        Ok(packet)
    }

    /// Whether the channels are those of a single stream.
    fn is_plain(&self) -> bool {
        match &self.head.mapping {
            Mapping::Channels(channels) => {
                let in_order = channels
                    .iter()
                    .enumerate()
                    .all(|(n, &from)| from == Some(n));
                self.streams.len() == 1 && in_order && channels.len() == self.streams[0].channels()
            }
            Mapping::Matrix(_) => false,
        }
    }

    fn amplify(&self, samples: &mut [f32]) {
        if let Some(gain) = self.gain {
            for sample in samples {
                *sample *= gain;
            }
        }
    }

    /// Makes the channels of the file from `samples` of those that were decoded.
    fn mix(&self, samples: usize, out: &mut Vec<f32>) {
        if samples == 0 {
            return;
        }
        let (channels, coupled) = (self.head.channels, self.head.coupled);
        let start = out.len();
        out.resize(start + samples * channels, 0.0);
        let out = &mut out[start..];
        // A decoded channel, and the next sample of it.
        let source = |index: usize| match index.checked_sub(2 * coupled) {
            Some(mono) => self.parts[coupled + mono].iter().step_by(1),
            None => self.parts[index / 2][index % 2..].iter().step_by(2),
        };
        let mut add = |channel: usize, index: usize, factor: f32| {
            let places = out[channel..].iter_mut().step_by(channels);
            for (place, &sample) in places.zip(source(index)) {
                *place += factor * sample;
            }
        };
        match &self.head.mapping {
            Mapping::Channels(indices) => {
                for (channel, index) in indices.iter().enumerate() {
                    if let &Some(index) = index {
                        add(channel, index, 1.0);
                    }
                }
            }
            Mapping::Matrix(matrix) => {
                let decoded = self.head.streams + coupled;
                for (channel, row) in matrix.chunks_exact(decoded).enumerate() {
                    for (index, &factor) in row.iter().enumerate() {
                        if factor != 0.0 {
                            add(channel, index, factor);
                        }
                    }
                }
            }
        }
        self.amplify(out);
    }
}
