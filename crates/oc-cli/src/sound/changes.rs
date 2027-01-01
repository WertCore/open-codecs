//! Codecs whose sample rate or channels can change in a recording. What comes then
//! goes to a file of its own.

use std::cell::{Cell, RefCell};
use std::mem;

use super::output::{Format, Writer};
use super::packets::Packets;
use super::track::AAC_FRAME;
use super::{play_changing, Played, Span};
use crate::ac3::Ac3;
use crate::dts::{Dts, Pcm};

/// Writes samples, in a new file if `change` has a format.
fn put<T>(
    writer: &mut Writer,
    change: &RefCell<Option<Format>>,
    silent: u64,
    samples: &[T],
    write: fn(&mut Writer, &[T]) -> Result<(), String>,
) -> Result<(), String> {
    if let Some(format) = change.take() {
        writer.next_part(format)?;
    }
    writer.silence(silent, samples.len())?;
    write(writer, samples)
}

/// Decodes the units of AC-3, which have check sums, so one is enough to follow.
pub fn play_ac3(
    ac3: &mut Ac3,
    packets: &mut Packets,
    span: &mut Span,
    writer: &mut Writer,
) -> Result<Played, String> {
    ac3.start();
    let length = ac3.length();
    let channels = Cell::new(ac3.speakers().len());
    let change = RefCell::new(None);
    let decode = |packet: &[u8], out: &mut Vec<f32>| {
        let rate = ac3.sample_rate();
        ac3.decode(packet, out)?;
        if ac3.sample_rate() != rate {
            channels.set(ac3.speakers().len());
            change.replace(Some(Format {
                channels: ac3.speakers().len() as u16,
                sample_rate: ac3.sample_rate(),
                bits: None,
                mask: ac3.mask(),
            }));
        }
        Ok(packet.len())
    };
    let sink = |silent, s: &[f32]| put(writer, &change, silent, s, Writer::floats);
    play_changing(packets, span, &channels, length, decode, sink)
}

/// A codec whose packets say what they are, but can be damaged without a trace.
trait Steady<T> {
    /// What makes two formats different.
    type Key: PartialEq;

    /// Decodes a packet. If it has another format, this adds nothing and returns that.
    fn decode(&mut self, packet: &[u8], out: &mut Vec<T>) -> Result<Option<Self::Key>, String>;

    /// Decodes these packets, and goes on with their format.
    fn follow(&mut self, packets: &[Vec<u8>], out: &mut Vec<T>) -> Result<(), String>;

    fn format(&self) -> Format;

    /// The samples per channel of a packet.
    fn length(&self) -> u32;
}

/// Decodes all packets. It takes several in another format to follow them; fewer are
/// taken for damage, and become silence.
fn play_steady<T: Copy + Default, C: Steady<T>>(
    codec: &mut C,
    packets: &mut Packets,
    span: &mut Span,
    writer: &mut Writer,
    write: fn(&mut Writer, &[T]) -> Result<(), String>,
) -> Result<Played, String> {
    /// So many in a row are enough.
    const SURE: usize = 8;
    let length = codec.length();
    let channels = Cell::new(usize::from(codec.format().channels));
    let change = RefCell::new(None);
    let mut held: Vec<Vec<u8>> = Vec::new();
    let (mut key, mut given_up) = (None, 0);
    let decode = |packet: &[u8], out: &mut Vec<T>| {
        let new = codec.decode(packet, out)?;
        if new != key || new.is_none() {
            // Those that were held were too few.
            let count = mem::take(&mut held).len();
            given_up += count as u64;
            let silence = count * codec.length() as usize * channels.get();
            out.splice(..0, std::iter::repeat(T::default()).take(silence));
        }
        key = new;
        if key.is_some() {
            held.push(packet.to_vec());
            if held.len() == SURE {
                key = None;
                codec.follow(&mem::take(&mut held), out)?;
                channels.set(codec.format().channels.into());
                change.replace(Some(codec.format()));
            }
        }
        Ok(packet.len())
    };
    let sink = |silent, samples: &[T]| put(writer, &change, silent, samples, write);
    let mut played = play_changing(packets, span, &channels, length, decode, sink)?;
    // The last ones, at the end.
    given_up += held.len() as u64;
    let heard = span.pass(held.len() as u64 * u64::from(codec.length()));
    writer.silence(heard, 0)?;
    played.frames += heard;
    if given_up > 0 {
        played.damaged += given_up;
        let error = || "a few packets in another format than the track".to_string();
        played.first_error.get_or_insert_with(error);
    }
    Ok(played)
}

struct Aac {
    config: oc_aac::Config,
    decoder: oc_aac::Decoder,
}

fn text(error: oc_aac::Error) -> String {
    error.to_string()
}

/// A frame that still has its ADTS header.
fn header_of(packet: &[u8]) -> Option<oc_aac::AdtsHeader> {
    let header = oc_aac::parse_adts(packet).ok();
    header.filter(|header| header.frame_length == packet.len())
}

impl Steady<f32> for Aac {
    type Key = (u32, usize);

    fn decode(&mut self, packet: &[u8], out: &mut Vec<f32>) -> Result<Option<Self::Key>, String> {
        let header = header_of(packet);
        let key = |config: &oc_aac::Config| (config.sample_rate, config.channels);
        let new = header.as_ref().map(|header| key(&header.config));
        if new.is_some_and(|new| new != key(&self.config)) {
            return Ok(new);
        }
        let payload = &packet[header.map_or(0, |header| header.header_len)..];
        self.decoder.decode_frame(payload, out).map_err(text)?;
        Ok(None)
    }

    fn follow(&mut self, packets: &[Vec<u8>], out: &mut Vec<f32>) -> Result<(), String> {
        let header = packets.first().and_then(|packet| header_of(packet));
        self.config = header.ok_or("no ADTS header")?.config;
        self.decoder = oc_aac::Decoder::new(self.config).map_err(text)?;
        for packet in packets {
            self.decode(packet, out)?;
        }
        Ok(())
    }

    fn format(&self) -> Format {
        Format {
            channels: self.config.channels as u16,
            sample_rate: self.config.sample_rate,
            bits: None,
            mask: 0,
        }
    }

    fn length(&self) -> u32 {
        AAC_FRAME
    }
}

pub fn play_aac(
    config: oc_aac::Config,
    packets: &mut Packets,
    span: &mut Span,
    writer: &mut Writer,
) -> Result<Played, String> {
    let decoder = oc_aac::Decoder::new(config).map_err(text)?;
    let mut aac = Aac { config, decoder };
    play_steady(&mut aac, packets, span, writer, Writer::floats)
}

impl<T: Pcm> Steady<T> for Dts {
    type Key = crate::dts::Key;

    fn decode(&mut self, unit: &[u8], out: &mut Vec<T>) -> Result<Option<Self::Key>, String> {
        Dts::decode(self, unit, out)
    }

    fn follow(&mut self, units: &[Vec<u8>], out: &mut Vec<T>) -> Result<(), String> {
        Dts::follow(self, units);
        for unit in units {
            Dts::decode(self, unit, out)?;
        }
        Ok(())
    }

    fn format(&self) -> Format {
        Format {
            channels: self.current().channels as u16,
            sample_rate: self.current().sample_rate,
            bits: self.bits(),
            mask: self.current().channel_mask,
        }
    }

    fn length(&self) -> u32 {
        self.current().unit as u32
    }
}

pub fn play_dts(
    dts: &mut Dts,
    packets: &mut Packets,
    span: &mut Span,
    writer: &mut Writer,
) -> Result<Played, String> {
    dts.start();
    let mut played = match dts.bits() {
        Some(_) => play_steady(dts, packets, span, writer, Writer::integers)?,
        None => play_steady(dts, packets, span, writer, Writer::floats)?,
    };
    played.left_out |= dts.is_damaged();
    Ok(played)
}
