//! AC-3 and E-AC-3, whose sample rate can change in a recording.

use std::cell::{Cell, RefCell};

use super::output::{Format, Writer};
use super::packets::Packets;
use super::{play_changing, Played, Span};
use crate::ac3::Ac3;

/// Decodes all units. Those of another sample rate go to files of their own.
pub fn play(
    ac3: &mut Ac3,
    packets: &mut Packets,
    span: &mut Span,
    writer: &mut Writer,
) -> Result<Played, String> {
    ac3.start();
    let length = ac3.length();
    let channels = Cell::new(ac3.info.speakers.len());
    let change = RefCell::new(None);
    let decode = |packet: &[u8], out: &mut Vec<f32>| {
        let rate = ac3.sample_rate();
        ac3.decode(packet, out)?;
        if ac3.sample_rate() != rate {
            channels.set(ac3.info.speakers.len());
            change.replace(Some(Format {
                channels: ac3.info.speakers.len() as u16,
                sample_rate: ac3.sample_rate(),
                bits: None,
                mask: ac3.mask(),
            }));
        }
        Ok(packet.len())
    };
    let sink = |silent, samples: &[f32]| {
        if let Some(format) = change.take() {
            writer.next_part(format)?;
        }
        writer.silence(silent, samples.len())?;
        writer.floats(samples)
    };
    play_changing(packets, span, &channels, length, decode, sink)
}
