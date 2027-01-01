//! Codecs whose sample rate or channels can change in a recording. See
//! [`super::play_codec`].

use super::output::{Format, Writer};
use super::packets::Packets;
use super::track::AAC_FRAME;
use super::{play_codec, Held, Played, Player, Span, Step};
use crate::ac3::Ac3;
use crate::dts::{Dts, Pcm};

/// AC-3 follows another sample rate. Units with other channels are mixed for those
/// of the track.
impl Player<f32> for Ac3 {
    /// The sample rate.
    type Key = u32;
    /// Frames have check sums.
    const SURE: usize = 1;

    fn decode(&mut self, unit: &[u8], out: &mut Vec<f32>) -> Result<Step<u32>, String> {
        let other = Ac3::decode(self, unit, out)?;
        Ok(other.map_or(Step::Done(unit.len()), Step::Other))
    }

    fn follow(&mut self, units: &[Held]) -> Result<Format, String> {
        Ac3::follow(self, units.first().map_or(&[], |unit| &unit.packet))?;
        Ok(Format {
            channels: self.speakers().len() as u16,
            sample_rate: self.sample_rate(),
            bits: None,
            mask: self.mask(),
        })
    }

    fn channels(&self) -> usize {
        self.speakers().len()
    }

    fn length(&self) -> u32 {
        Ac3::length(self)
    }
}

pub fn play_ac3(
    ac3: &mut Ac3,
    packets: &mut Packets,
    span: &mut Span,
    writer: &mut Writer,
) -> Result<Played, String> {
    ac3.start();
    play_codec(ac3, packets, span, writer)
}

/// Where only a sync word of a few bits says that a packet is one.
const NO_CHECK_SUM: usize = 8;

struct Aac {
    config: oc_aac::Config,
    decoder: oc_aac::Decoder,
}

impl Aac {
    fn new(config: oc_aac::Config) -> Result<Aac, String> {
        let decoder = oc_aac::Decoder::new(config).map_err(text)?;
        Ok(Aac { config, decoder })
    }
}

fn text(error: oc_aac::Error) -> String {
    error.to_string()
}

/// A frame that still has its ADTS header.
fn header_of(packet: &[u8]) -> Option<oc_aac::AdtsHeader> {
    let header = oc_aac::parse_adts(packet).ok();
    header.filter(|header| header.frame_length == packet.len())
}

impl Player<f32> for Aac {
    /// Sample rate and channels.
    type Key = (u32, usize);
    const SURE: usize = NO_CHECK_SUM;

    fn decode(&mut self, packet: &[u8], out: &mut Vec<f32>) -> Result<Step<(u32, usize)>, String> {
        let header = header_of(packet);
        let key = |config: &oc_aac::Config| (config.sample_rate, config.channels);
        let new = header.as_ref().map(|header| key(&header.config));
        if let Some(new) = new.filter(|&new| new != key(&self.config)) {
            return Ok(Step::Other(new));
        }
        let payload = &packet[header.map_or(0, |header| header.header_len)..];
        self.decoder.decode_frame(payload, out).map_err(text)?;
        Ok(Step::Done(packet.len()))
    }

    fn follow(&mut self, packets: &[Held]) -> Result<Format, String> {
        let header = packets.first().and_then(|first| header_of(&first.packet));
        let config = header.ok_or("no ADTS header")?.config;
        *self = Aac::new(config)?;
        Ok(Format {
            channels: config.channels as u16,
            sample_rate: config.sample_rate,
            bits: None,
            mask: 0,
        })
    }

    fn channels(&self) -> usize {
        self.config.channels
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
    play_codec(&mut Aac::new(config)?, packets, span, writer)
}

impl<T: Pcm> Player<T> for Dts {
    type Key = crate::dts::Key;
    /// The check sum of a header is optional.
    const SURE: usize = NO_CHECK_SUM;

    fn decode(&mut self, unit: &[u8], out: &mut Vec<T>) -> Result<Step<Self::Key>, String> {
        let other = Dts::decode(self, unit, out)?;
        Ok(other.map_or(Step::Done(unit.len()), Step::Other))
    }

    fn follow(&mut self, units: &[Held]) -> Result<Format, String> {
        let units = units.iter().map(|unit| &unit.packet[..]);
        if !Dts::follow(self, units) {
            return Err("no DTS frame that can be decoded".into());
        }
        let info = self.current();
        Ok(Format {
            channels: info.channels as u16,
            sample_rate: info.sample_rate,
            bits: self.bits(),
            mask: info.channel_mask,
        })
    }

    fn channels(&self) -> usize {
        self.current().channels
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
        Some(_) => play_codec::<i32, _>(dts, packets, span, writer)?,
        None => play_codec::<f32, _>(dts, packets, span, writer)?,
    };
    played.left_out |= dts.is_damaged();
    Ok(played)
}
